"""Streamlit UI: one request form, the clarification pause, the brief and both downloads."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from scout.brief import MarketBrief, to_markdown
from scout.graph import build_graph, entry_state
from scout.jobs import AdzunaClient, make_search_tool

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", layout="centered")
st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market brief from live job ads (Adzuna). Every number links back to the ads behind it.")

REQUIRED = ["GOOGLE_API_KEY", "GEMINI_MODEL", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"]
missing = [k for k in REQUIRED if not os.getenv(k)]
if missing:
    st.error(f"Missing settings in .env: {', '.join(missing)}. See README > Setup.")
    st.stop()


def new_graph():
    from langchain_google_genai import ChatGoogleGenerativeAI
    model = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"], temperature=0, max_retries=0, timeout=60)
    if os.getenv("GEMINI_FALLBACK_MODEL"):  # used only when the primary is overloaded (503/504/429) after retries
        from scout.prompts import FallbackModel
        model = FallbackModel(model, ChatGoogleGenerativeAI(model=os.environ["GEMINI_FALLBACK_MODEL"], temperature=0,
                                                            max_retries=0, timeout=60))
    client = AdzunaClient(os.environ["ADZUNA_APP_ID"], os.environ["ADZUNA_APP_KEY"])
    return build_graph(model, lambda country: make_search_tool(client, country))


ss = st.session_state
ss.setdefault("thread", None)
ss.setdefault("result", None)
ss.setdefault("busy", False)
ss.setdefault("nonce", 0)
ss.setdefault("graph", None)  # graph + InMemorySaver per browser session (PLAN §2); lost on reload, which the UI explains  # new form key after each submit, so a queued duplicate click hits a form that no longer exists


def run(payload) -> None:
    ss.busy = True
    try:
        with st.spinner("Working: interpreting, searching and analysing ads…"):
            ss.result = ss.graph.invoke(payload, {"configurable": {"thread_id": ss.thread}})
    finally:
        ss.busy = False


with st.form(f"request-{ss.nonce}"):
    text = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  ·  Engineer, Texas")
    jd = st.text_area("Optional: paste the client's draft job ad to compare it with the market",
                      help="Sent to Gemini for title/pay extraction; never saved or exported.", max_chars=8000)
    if st.form_submit_button("Start", disabled=ss.busy) and text.strip():
        ss.nonce += 1
        ss.thread = str(uuid.uuid4())  # new search = new thread
        ss.graph = new_graph()
        run(entry_state(text, datetime.now(timezone.utc), jd))

out = ss.result
if out is None:
    st.stop()

pause = out.get("__interrupt__")
if pause:
    questions = pause[0].value["questions"]
    st.subheader("A few questions before searching")
    with st.form(f"clarify-{ss.thread}-{len(out.get('exchanges', []))}"):
        answers = {q["id"]: st.text_input(q["text"], key=f"{ss.thread}-{q['id']}-{len(out.get('exchanges', []))}")
                   for q in questions}
        if st.form_submit_button("Continue", disabled=ss.busy):
            # Resume only if this form still matches the graph's pending pause (rejects stale/duplicate submits).
            snap = ss.graph.get_state({"configurable": {"thread_id": ss.thread}}) if ss.graph else None
            if snap is None:
                st.warning("This session was reset, so the paused search is gone. Start the search again.")
                st.stop()
            if snap.next == ("clarify",):
                run(Command(resume=answers))
                st.rerun()
            else:
                st.warning("This question is no longer pending. Start a new search.")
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
