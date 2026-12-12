"""Terminal driver: run one request, answer pauses on stdin (or --answer id=text), optionally save a sample folder.

    python cli.py "Engineer, Texas" --answer discipline=Software --answer scope="Austin only" --out samples/ambiguous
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--answer", action="append", default=[], help="id=text, used before prompting")
    ap.add_argument("--out", type=Path, help="folder for brief.json, brief.md, conversation.md")
    ap.add_argument("--jd", type=Path, help="optional text file with the client's draft job ad to compare")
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
    graph = build_graph(model, lambda country: make_search_tool(client, country))
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    preset = dict(a.split("=", 1) for a in args.answer)

    log = [f"**Request:** {args.request}", ""]
    start = time.time()
    jd = args.jd.read_text() if args.jd else None
    out = graph.invoke(entry_state(args.request, datetime.now(timezone.utc), jd), cfg)
    while out.get("__interrupt__"):
        answers = {}
        for q in out["__interrupt__"][0].value["questions"]:
            a = preset.pop(q["id"], None)
            if a is None:
                a = input(f"{q['text']} > ")
            else:
                print(f"{q['text']} > {a}")
            answers[q["id"]] = a
            log += [f"**Agent asked:** {q['text']}", f"**User answered:** {a}", ""]
        out = graph.invoke(Command(resume=answers), cfg)
    elapsed = time.time() - start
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
