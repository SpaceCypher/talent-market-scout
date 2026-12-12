"""Streamlit UI: the request form, both pauses (clarifying questions, plan review), the brief and both downloads."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

import streamlit as st
from dotenv import load_dotenv
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.brief import MarketBrief, to_markdown
from scout.graph import build_graph, entry_state, user_key
from scout.jobs import AdzunaClient, make_search_tool

load_dotenv()
SETTINGS = ["GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_FALLBACK_MODEL", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"]
try:  # Streamlit Community Cloud: read the same settings from st.secrets when they are not in the environment
    for k in SETTINGS:
        if not os.getenv(k) and k in st.secrets:
            os.environ[k] = str(st.secrets[k])
except Exception:  # no secrets file locally: .env is used instead
    pass

st.set_page_config(page_title="Talent Market Scout", layout="centered")
st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market brief from live job ads (Adzuna). Every number links back to the ads behind it.")

missing = [k for k in SETTINGS if k != "GEMINI_FALLBACK_MODEL" and not os.getenv(k)]
if missing:
    st.error(f"Missing settings: {', '.join(missing)}. See README > Setup.")
    st.stop()


@st.cache_resource
def shared_store() -> InMemoryStore:
    """Long-term memory (LangGraph Store) shared by every session on this server, keyed by user name."""
    return InMemoryStore()


def new_graph():
    from langchain_google_genai import ChatGoogleGenerativeAI
    model = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"], temperature=0, max_retries=0, timeout=60)
    if os.getenv("GEMINI_FALLBACK_MODEL"):  # used only when the primary is overloaded (503/504/429) after retries
        from scout.prompts import FallbackModel
        model = FallbackModel(model, ChatGoogleGenerativeAI(model=os.environ["GEMINI_FALLBACK_MODEL"], temperature=0,
                                                            max_retries=0, timeout=60))
    client = AdzunaClient(os.environ["ADZUNA_APP_ID"], os.environ["ADZUNA_APP_KEY"])
    return build_graph(model, lambda country: make_search_tool(client, country), store=shared_store())


ss = st.session_state
ss.setdefault("thread", None)
ss.setdefault("result", None)
ss.setdefault("busy", False)
ss.setdefault("nonce", 0)     # new form key after each submit, so a queued duplicate click hits a form that no longer exists
ss.setdefault("graph", None)  # graph + InMemorySaver per browser session (PLAN §2); lost on reload, which the UI explains

with st.sidebar:
    ss.setdefault("anon", f"session-{uuid.uuid4().hex[:8]}")
    name = st.text_input("Your name (optional)", placeholder="Leave empty to keep preferences to this session",
                         help="Preferences such as currency are remembered for this name across runs (LangGraph Store).")
    user = name.strip() or ss.anon  # never a shared default: one visitor cannot see another's preferences
    saved = shared_store().get(("preferences", user_key(user)), "currency")
    st.caption(f"Remembered: {saved.value}" if saved else "Nothing remembered yet.")


def run(payload) -> None:
    ss.busy = True
    try:
        with st.spinner("Working: interpreting, searching and analysing ads…"):
            cfg = {"configurable": {"thread_id": ss.thread, "user_id": ss.thread_user}, "max_concurrency": 4}
            ss.result = ss.graph.invoke(payload, cfg)
    finally:
        ss.busy = False


def pending_node() -> tuple | None:
    """The node the graph is paused at, or None if this session's graph is gone (reload/restart)."""
    snap = ss.graph.get_state({"configurable": {"thread_id": ss.thread}}) if ss.graph else None
    return snap.next if snap else None


with st.form(f"request-{ss.nonce}"):
    text = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  ·  Engineer, Texas")
    review = st.checkbox("Let me review the search plan before searching", value=True)
    jd = st.text_area("Optional: paste the client's draft job ad to compare it with the market",
                      help="Sent to Gemini for title/pay extraction; never saved or exported.", max_chars=8000)
    if st.form_submit_button("Start", disabled=ss.busy) and text.strip():
        ss.nonce += 1
        ss.thread = str(uuid.uuid4())  # new search = new thread
        ss.thread_user = user  # frozen for this thread: renaming mid-run cannot move answers to another name
        ss.graph = new_graph()
        run(entry_state(text, datetime.now(timezone.utc), jd, review_plan=review))

out = ss.result
if out is None:
    st.stop()

pause = out.get("__interrupt__")
if pause:
    value = pause[0].value
    step = len(out.get("exchanges", []))
    if value.get("kind") == "plan":
        plan = value["plan"]
        st.subheader("Review the search plan")
        st.markdown(f"**Location:** {plan['location']} · **Dates:** last {plan['window_days']} days · "
                    f"**Broadening:** {plan['broadening']}  \n*{plan['rationale']}*")
        with st.form(f"plan-{ss.thread}-{step}"):
            titles = st.text_area("Job titles to search (one per line, up to 3)", "\n".join(plan["titles"]))
            target = st.number_input("Target number of relevant ads", 10, 150, int(plan["target"]), step=5)
            c1, c2, c3 = st.columns(3)
            approve = c1.form_submit_button("Approve plan", disabled=ss.busy)
            edit = c2.form_submit_button("Use my edits", disabled=ss.busy)
            cancel = c3.form_submit_button("Cancel", disabled=ss.busy)
        reply = ({"action": "approve"} if approve else
                 {"action": "edit", "titles": titles.splitlines(), "target": target} if edit else
                 {"action": "cancel"} if cancel else None)
        expected = ("approve_plan",)
    else:
        st.subheader("A few questions before searching")
        with st.form(f"clarify-{ss.thread}-{step}"):
            answers = {q["id"]: st.text_input(q["text"], key=f"{ss.thread}-{q['id']}-{step}") for q in value["questions"]}
            reply = answers if st.form_submit_button("Continue", disabled=ss.busy) else None
        expected = ("clarify",)
    if reply is not None:
        # Resume only if the graph is still paused at this exact step (rejects stale/duplicate submits).
        now_at = pending_node()
        if now_at is None:
            st.warning("This session was reset, so the paused search is gone. Start the search again.")
        elif now_at == expected:
            run(Command(resume=reply))
            st.rerun()
        else:
            st.warning("This step is no longer pending. Start a new search.")
    st.stop()

if not out.get("brief"):
    st.warning(out.get("stop_reason") or "The run stopped before producing a brief.")
    st.stop()

b = MarketBrief.model_validate(out["brief"])
if b.status == "failed":
    st.error(f"No brief: {b.run_notes.stop_reason or 'the search failed'}. Nothing here is a market claim.")
    with st.expander("Run details"):
        st.json(b.run_notes.model_dump())
    st.stop()

if b.status != "complete":
    st.info(f"Status: {b.status}. {b.run_notes.stop_reason or ''}")
md = to_markdown(b)
st.markdown(md)
c1, c2 = st.columns(2)
c1.download_button("Download brief.json", json.dumps(b.model_dump(mode="json"), indent=2), "brief.json", "application/json")
c2.download_button("Download brief.md", md, "brief.md", "text/markdown")

with st.expander("Trace a number: ads behind each insight"):
    ev = {e.id: e for e in b.evidence}
    for ins in b.insights:
        st.markdown(f"**{ins.statement}** ({ins.support_n} ads)")
        st.dataframe([{"id": i, "title": ev[i].title, "employer": ev[i].employer, "date": (ev[i].created_utc or "")[:10],
                       "annual midpoint": ev[i].annual_midpoint, "skills": ", ".join(ev[i].skills), "link": ev[i].source_ref}
                      for i in ins.evidence_ids], hide_index=True,
                     column_config={"link": st.column_config.LinkColumn()})
