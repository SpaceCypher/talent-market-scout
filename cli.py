"""Terminal driver: run one request, answer pauses on stdin (or --answer id=text), optionally save a sample folder.

    python cli.py "Engineer, Texas" --answer discipline=Software --answer scope="Austin only" --out samples/ambiguous
    python cli.py "Data Analyst, Pune" --review-plan --plan "edit: Data Analyst; BI Analyst; target=40"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scout.brief import MarketBrief, to_markdown
from scout.graph import build_graph, entry_state
from scout.jobs import AdzunaClient, make_search_tool


MEMORY = Path(__file__).with_name(".scout_memory.json")  # local only, gitignored


def load_memory(path: Path):
    """CLI runs are separate processes, so the Store's preferences are loaded from / saved to a small JSON file."""
    from langgraph.store.memory import InMemoryStore
    store = InMemoryStore()
    try:
        for user, value in json.loads(path.read_text()).items():
            store.put(("preferences", user), "currency", value)
    except (OSError, ValueError):
        pass
    return store


def save_memory(store, path: Path) -> None:
    items = store.search(("preferences",), limit=1000)
    path.write_text(json.dumps({i.namespace[1]: i.value for i in items}, indent=2))


def parse_plan_reply(text: str) -> dict:
    t = text.strip()
    if t.lower().startswith("edit:"):
        parts = [x.strip() for x in t[5:].split(";") if x.strip()]
        target = next((x.split("=", 1)[1] for x in parts if x.lower().startswith("target=")), None)
        titles = [x for x in parts if not x.lower().startswith("target=")]
        return {"action": "edit", "titles": titles} | ({"target": target} if target else {})
    if t.lower() in ("approve", "a", "yes", "y", "ok"):
        return {"action": "approve"}
    if t.lower() in ("cancel", "c"):
        return {"action": "cancel"}
    raise ValueError(f"Unrecognized plan reply {t!r}: use approve, cancel or 'edit: Title A; Title B; target=40'")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--answer", action="append", default=[], help="id=text, used before prompting")
    ap.add_argument("--out", type=Path, help="folder for brief.json, brief.md, conversation.md")
    ap.add_argument("--jd", type=Path, help="optional text file with the client's draft job ad to compare")
    ap.add_argument("--review-plan", action="store_true", help="pause to approve or edit the search plan before searching")
    ap.add_argument("--plan", help='plan review reply: "approve", "cancel" or "edit: Title A; Title B; target=40"')
    ap.add_argument("--user", default="default", help="name whose preferences (e.g. currency) are remembered within this process")
    args = ap.parse_args()
    load_dotenv(Path(__file__).with_name(".env"))
    missing = [k for k in ("GOOGLE_API_KEY", "GEMINI_MODEL", "ADZUNA_APP_ID", "ADZUNA_APP_KEY") if not os.getenv(k)]
    if missing:
        print(f"Missing in .env: {', '.join(missing)}", file=sys.stderr)
        return 2

    from langchain_google_genai import ChatGoogleGenerativeAI
    model = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"], temperature=0, max_retries=0, timeout=60)
    if os.getenv("GEMINI_FALLBACK_MODEL"):  # used only when the primary is overloaded (503/504/429) after retries
        from scout.prompts import FallbackModel
        model = FallbackModel(model, ChatGoogleGenerativeAI(model=os.environ["GEMINI_FALLBACK_MODEL"], temperature=0,
                                                            max_retries=0, timeout=60))
    client = AdzunaClient(os.environ["ADZUNA_APP_ID"], os.environ["ADZUNA_APP_KEY"])
    store = load_memory(MEMORY)
    graph = build_graph(model, lambda country: make_search_tool(client, country), store=store)
    cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": args.user}, "max_concurrency": 4}
    preset = dict(a.split("=", 1) for a in args.answer)

    log = [f"**Request:** {args.request}", ""]
    start = time.time()
    jd = args.jd.read_text() if args.jd else None
    out = graph.invoke(entry_state(args.request, datetime.now(timezone.utc), jd, review_plan=args.review_plan), cfg)
    while out.get("__interrupt__"):
        value = out["__interrupt__"][0].value
        if value.get("kind") == "plan":
            p = value["plan"]
            shown = f"Search plan: titles {p['titles']} in {p['location']}, last {p['window_days']} days, target {p['target']}"
            print(shown)
            while True:
                text = args.plan or input('approve / cancel / "edit: Title A; Title B; target=40" > ')
                try:
                    reply = parse_plan_reply(text)
                    break
                except ValueError as exc:
                    if args.plan:
                        print(exc, file=sys.stderr)
                        return 2
                    print(exc)
            log += [f"**Agent proposed:** {shown}", f"**User replied:** {text}", ""]
            out = graph.invoke(Command(resume=reply), cfg)
            continue
        answers = {}
        for q in value["questions"]:
            a = preset.pop(q["id"], None)
            if a is None:
                a = input(f"{q['text']} > ")
            else:
                print(f"{q['text']} > {a}")
            answers[q["id"]] = a
            log += [f"**Agent asked:** {q['text']}", f"**User answered:** {a}", ""]
        out = graph.invoke(Command(resume=answers), cfg)
    elapsed = time.time() - start
    save_memory(store, MEMORY)
    if not any(line.startswith("**Agent asked") for line in log):
        log.append("No clarifying questions were asked: the request was clear.")

    if not out.get("brief"):
        print(f"Stopped: {out.get('stop_reason')}", file=sys.stderr)
        return 1
    b = MarketBrief.model_validate(out["brief"])
    if b.status == "failed":  # never export a failed run as if it were a market brief
        print(f"Failed: {b.run_notes.stop_reason}", file=sys.stderr)
        return 1
    md = to_markdown(b)
    print(md)
    print(f"[{b.status}] {elapsed:.0f}s, {b.run_notes.model_calls} model calls, {len(b.run_notes.queries)} searches",
          file=sys.stderr)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "brief.json").write_text(json.dumps(b.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n")
        (args.out / "brief.md").write_text(md)
        log += ["", f"Run: {b.as_of_utc}, model {b.run_notes.model_id}, {b.run_notes.model_calls} model calls, "
                    f"{len(b.run_notes.queries)} job searches, {elapsed:.0f}s, status {b.status}."]
        (args.out / "conversation.md").write_text("# Conversation\n\n" + "\n".join(log) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
