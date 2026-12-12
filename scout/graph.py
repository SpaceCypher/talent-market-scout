"""Graph wiring: nodes return partial updates, routing decisions live in conditional edges."""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send, interrupt
from langchain_core.runnables import RunnableConfig

from . import analysis, brief, schemas
from .prompts import ANALYSE, CHOOSE, INTERPRET, PLAN, as_data, is_quota_error, safe_error, structured, with_retry
from .schemas import (
    COUNTRIES, PLACE_ALIASES, AdEvidence, Attempt, BatchResult, Exchange, IntakeDecision, PlanProposal, Posting,
    PageResult, Question, ScoutState, SearchArgs, SearchPlan,
)
from .skills import canonical, is_pay_quote, mentioned, norm, quote_in

TARGET = 75
PER_PAGE = 50
PAGES_PER_ROUND = 2
MAX_ROUNDS = 3          # initial + the assessment's two broadening retries
MAX_LOGICAL_PAGES = 6
MAX_CLARIFY_ROUNDS = 2
BATCH_SIZE = 10
SNIPPET_CHARS = 1500
MODEL_CALL_CEILING = 60


def next_window(state: ScoutState) -> Optional[int]:
    """Window for the next broadening round: an untried variant at 30 days first, then 60 days; None if nothing is left."""
    p, rnd = state["plan"], state["round_index"] + 1
    tried = {(norm(a.title), norm(a.location), a.window_days) for a in state["attempts"]}
    untried = lambda w: any((norm(t), norm(l), w) not in tried for t in p.titles for l in p.locations)
    if rnd == 1 and untried(30):
        return 30
    return 60 if untried(60) else None


def place_names(location: str) -> list[str]:
    """Requested place first, then reviewed aliases of the same place."""
    for group in PLACE_ALIASES:
        if norm(location) in group:
            return [location] + sorted(n.title() for n in group if n != norm(location))
    return [location]


def user_key(user_id: object) -> str:
    """Store namespaces cannot contain '.', so names are reduced to a safe, stable key."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(user_id or "default").strip())[:64] or "default"


def declines(answer: str) -> bool:
    """An explicit no. Anything that is neither a clear yes nor a clear no is not remembered."""
    return bool(re.match(r"^(n|no|nope|not|never|don'?t|decline|reject)\b", norm(answer))) or bool(
        re.search(r"\b(not ok|unacceptable|no thanks)\b", norm(answer)))


def accepts(answer: str, local: str) -> bool:
    """Strict yes: anything negated or unclear means no, so pay is suppressed rather than shown in the wrong currency."""
    a = norm(answer)
    negated = re.search(r"\b(no|not|never|don'?t|un\w+|reject\w*|decline\w*)\b", a)
    return bool(re.match(rf"^(y|yes|ok|okay|sure|fine|{re.escape(norm(local))})\b", a)) and not negated


def place_parts(row: Posting, scope: str) -> set[str]:
    """Place names an ad can match. City scope ignores country/state levels so 'New York' city never matches Albany, NY."""
    display = [x for x in row.location.split(",") if norm(x)]
    if scope == "city":
        return {norm(x) for x in row.area[2:] + display[:1] if norm(x)}
    return {norm(x) for x in row.area + display if norm(x)}


def unconsumed_pages(attempts: list[Attempt]) -> bool:
    """True if any query's last fetched page was full, i.e. more provider results were never read."""
    last: dict[tuple, Attempt] = {}
    for a in attempts:
        if a.page:
            last[(norm(a.title), norm(a.location), a.window_days)] = a
    return any(a.returned >= PER_PAGE for a in last.values())


def entry_state(raw_request: str, now: datetime, jd_text: Optional[str] = None, review_plan: bool = False) -> ScoutState:
    return ScoutState(
        raw_request=raw_request.strip()[:500], as_of=now, request=None, questions=[], exchanges=[],
        clarify_rounds=0, status="running", plan=None, round_index=0, window=30, query=None, call_id=None, page_no=1,
        next_step="", truncated=False, model_calls=0, suppress_pay=False, target_reached=False, attempts=[], page=None, pending=[], seen={},
        postings={}, results={}, notes=[], stop_reason=None, metrics=None, brief=None,
        jd_text=(jd_text or "").strip() or None, jd_comparison=None,
        review_plan=review_plan, target=0, batch_out=[], requested_currency=None,
    )


def build_graph(
    model: BaseChatModel,
    search_tool_factory: Callable[[str], BaseTool],
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    checkpointer=None,
    target: int = TARGET,
    store: Optional[BaseStore] = None,
):
    """search_tool_factory(country) -> the bound @tool search_jobs. Clients and keys never enter state."""
    tools: dict[str, BaseTool] = {}

    def tool_for(country: str) -> BaseTool:
        if country not in tools:
            tools[country] = search_tool_factory(country)
        return tools[country]

    # ---------- intake ----------

    def interpret(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict:
        ns = ("preferences", user_key((config.get("configurable") or {}).get("user_id")))  # LangGraph Store, per user
        saved = store.get(ns, "currency")
        prefs = dict(saved.value) if saved else {}
        learned: dict = {}  # only what this run learned; merged into the latest stored value on write

        def remember() -> None:
            latest = store.get(ns, "currency")  # re-read so a concurrent run's newer answers are kept
            merged = dict(latest.value) if latest else {}
            if "currency" in learned:
                merged["currency"] = learned["currency"]
            if learned.get("local_ok"):
                merged["local_ok"] = {**merged.get("local_ok", {}), **learned["local_ok"]}
            if learned:
                store.put(ns, "currency", merged)
        countries = ", ".join(f"{k}: {v[0]}" for k, v in COUNTRIES.items())
        data = {"request": state["raw_request"],
                "exchanges": [e.model_dump() for e in state["exchanges"]]}

        def check(d: IntakeDecision) -> Optional[str]:
            if d.status == "clear" and d.request is None:
                return "status is clear but request is null"
            if d.status == "clear" and d.request.country not in COUNTRIES:
                return f"country must be one of {list(COUNTRIES)}"
            if d.status == "needs_input" and not 1 <= len(d.questions) <= 3:
                return "needs_input requires 1-3 questions"
            if len({q.id for q in d.questions}) != len(d.questions):
                return "question ids must be unique"
            return None

        decision, err, calls = structured(model, IntakeDecision, INTERPRET.format(countries=countries), data, check)
        update: dict = {"model_calls": state["model_calls"] + calls}
        if decision is None:
            return update | {"status": "failed", "stop_reason": f"Could not interpret the request ({err})."}
        if decision.status == "cancel":
            return update | {"status": "cancelled", "stop_reason": "Cancelled by the user."}
        if decision.status == "needs_input":
            return update | {"status": "needs_input", "questions": decision.questions}
        req, notes = decision.request, list(decision.assumptions)
        country, local = COUNTRIES[req.country][0], COUNTRIES[req.country][1]
        suppress = False
        asked = state.get("requested_currency")  # "USD->INR" once asked: trust the question, not a re-reading
        if asked and asked.split("->")[1] == local:
            req = req.model_copy(update={"currency": asked.split("->")[0]})
        if req.currency:
            learned["currency"] = req.currency.upper()  # remember an explicit choice for future runs
        elif prefs.get("currency"):
            req = req.model_copy(update={"currency": prefs["currency"]})
            notes.append(f"Using your saved currency preference ({prefs['currency']}).")
        if req.currency and req.currency.upper() != local:
            pair = f"{req.currency.upper()}->{local}"
            answer = next((e.answers.get("currency") for e in reversed(state["exchanges"]) if "currency" in e.answers), None)
            if asked != pair:
                answer = None  # an earlier answer was about a different currency pair: never reuse it
            remembered = (prefs.get("local_ok") or {}).get(pair)
            if answer is None and remembered is not None:
                answer = "yes" if remembered else "no"
                notes.append(f"Applied your saved answer about {local} pay from a previous run.")
            elif answer and (accepts(answer, local) or declines(answer)):  # blank or unclear answers are not remembered
                learned["local_ok"] = {pair: accepts(answer, local)}
            if answer is None and state["clarify_rounds"] < MAX_CLARIFY_ROUNDS:
                remember()
                return update | {"status": "needs_input", "requested_currency": pair, "questions": [Question(
                    id="currency", field="currency",
                    text=f"Job ads in {country} report pay in {local} and we do not convert currencies. Is {local} OK? (yes/no)")]}
            if answer and accepts(answer, local):
                notes.append(f"Pay reported in {local} (user accepted local currency instead of {req.currency.upper()}).")
            else:
                suppress = True
                notes.append(f"Pay suppressed: {req.currency.upper()} was requested, the source reports {local}, and no FX conversion is done.")
            req = req.model_copy(update={"currency": local})
        remember()
        return update | {"status": "running", "request": req, "questions": [], "notes": notes, "suppress_pay": suppress}

    def clarify(state: ScoutState) -> dict:
        # Nothing with side effects before interrupt(): LangGraph re-runs this node from the top on resume.
        questions = state["questions"]
        answers = interrupt({"kind": "questions", "questions": [q.model_dump() for q in questions]})
        known = {q.id for q in questions}
        clean = {k: str(v).strip()[:300] for k, v in (answers or {}).items() if k in known}
        return {"exchanges": state["exchanges"] + [Exchange(questions=questions, answers=clean)],
                "clarify_rounds": state["clarify_rounds"] + 1, "questions": []}

    def explain_stop(state: ScoutState) -> dict:
        if state["status"] == "needs_input":
            return {"status": "failed", "stop_reason":
                    "Still unclear after two rounds of questions. Try e.g. 'Software Engineer, Austin' or 'Data Analyst, Bangalore'."}
        return {}

    def route_intake(state: ScoutState) -> str:
        if state["status"] == "running":
            return "plan"
        if state["status"] == "needs_input" and state["clarify_rounds"] < MAX_CLARIFY_ROUNDS:
            return "clarify"
        return "explain_stop"

    # ---------- search ----------

    def plan(state: ScoutState) -> dict:
        req = state["request"]

        def check(p: PlanProposal) -> Optional[str]:
            if len({norm(t) for t in p.titles}) != len(p.titles):
                return "duplicate title variants"
            return None

        p, err, calls = structured(model, PlanProposal, PLAN, req.model_dump(), check)
        update = {"model_calls": state["model_calls"] + calls}
        if p is None:  # deterministic fallback keeps the run alive with the user's own wording
            p = PlanProposal(titles=[req.role], rationale="Fallback: model plan invalid.")
            update["notes"] = [f"Search plan fell back to the requested title ({err})."]
        # Hard filters are code-owned: the requested title and place always come first; places only from the reviewed table.
        titles = [req.role] + [t for t in p.titles if norm(t) != norm(req.role)]
        plan_ = SearchPlan(titles=titles[:3], locations=[req.location], rationale=p.rationale)
        return update | {"plan": plan_, "round_index": 0, "window": 30, "page_no": 1, "query": None, "target": target}

    def approve_plan(state: ScoutState) -> dict:
        """Second pause: show the plan, let the user approve it, edit titles/target, or cancel. No side effects before interrupt()."""
        p, t = state["plan"], state["target"]
        reply = interrupt({"kind": "plan", "plan": {"titles": p.titles, "location": p.locations[0], "window_days": 30,
                                                    "broadening": "up to 2 retries: another title at 30 days, then 60 days",
                                                    "target": t, "rationale": p.rationale}})
        reply = reply if isinstance(reply, dict) else {}
        action = str(reply.get("action", "approve")).lower()
        question = Question(id="plan", field="plan",
                            text=f"Search plan: titles {p.titles} in {p.locations[0]}, target {t} relevant ads. Approve or edit?")
        if action == "cancel":
            return {"status": "cancelled", "stop_reason": "Cancelled by the user at plan review.",
                    "exchanges": state["exchanges"] + [Exchange(questions=[question], answers={"plan": "cancelled"})]}
        update: dict = {}
        said = "approved"
        if action == "edit":
            titles = [str(x).strip()[:80] for x in reply.get("titles") or [] if str(x).strip()]
            titles = list(dict.fromkeys(titles))[:3]
            if titles:
                update["plan"] = p.model_copy(update={"titles": titles})
            try:
                new_t = int(reply.get("target", t))
            except (TypeError, ValueError):
                new_t = t
            update["target"] = min(150, max(10, new_t))
            said = f"edited: titles {titles or p.titles}, target {update['target']}"
        return update | {"exchanges": state["exchanges"] + [Exchange(questions=[question], answers={"plan": said})],
                         "notes": [f"User {said} the search plan." if said == "approved" else f"User {said.replace('edited', 'edited the search plan', 1)}."]}

    def choose(state: ScoutState) -> dict:
        p, req, window = state["plan"], state["request"], state["window"]
        tried = {(norm(a.title), norm(a.location), a.window_days) for a in state["attempts"]}
        options = [(t, l) for t in p.titles for l in p.locations if (norm(t), norm(l), window) not in tried]
        if not options:
            return {"query": None, "stop_reason": "All approved title and location variants were searched."}
        def failure(reason: str, calls: int = 0) -> dict:
            marker = Attempt(round=state["round_index"], title="(none)", location="(none)", window_days=window, page=0,
                             at=clock(), tries=0, returned=0, outcome="fatal_error", error=reason)
            return {"query": None, "model_calls": state["model_calls"] + calls,
                    "attempts": state["attempts"] + [marker], "stop_reason": reason}

        if state["model_calls"] >= MODEL_CALL_CEILING:
            return failure("Model call budget reached before choosing a search.")

        bound = model.bind_tools([tool_for(req.country)])
        history = [{"title": a.title, "location": a.location, "window_days": a.window_days, "page": a.page,
                    "returned": a.returned, "new_unique": a.new_unique} for a in state["attempts"]]
        relevant = sum(r.decision == "relevant" for r in state["results"].values())
        messages = [SystemMessage(CHOOSE.format(window=window)), HumanMessage(as_data({
            "role": req.role, "allowed_untried": [{"title": t, "location": l} for t, l in options],
            "window_days": window, "previous_attempts": history, "relevant_so_far": relevant, "target": state["target"]}))]
        calls, error = 0, None
        for _ in range(min(2, MODEL_CALL_CEILING - state["model_calls"])):
            calls += 1
            try:
                msg = bound.invoke(messages) if getattr(model, "retries_inside", False) else with_retry(lambda: bound.invoke(messages))
            except Exception as exc:
                error = "quota" if is_quota_error(exc) else type(exc).__name__
                if error == "quota":
                    break
                continue
            tc = msg.tool_calls
            if len(tc) != 1 or tc[0]["name"] != "search_jobs":
                error = f"expected exactly one search_jobs call, got {[c['name'] for c in tc] or 'text'}"
            else:
                try:
                    args = SearchArgs.model_validate({k: tc[0]["args"].get(k) for k in ("title", "location", "window_days")})
                    match = next(((t, l) for t, l in options if norm(t) == norm(args.title) and norm(l) == norm(args.location)), None)
                    if match:  # case/spacing differences are fine; search with the plan's own spelling
                        args = args.model_copy(update={"title": match[0], "location": match[1]})
                    if match is None:
                        error = f"({args.title}, {args.location}) is not an allowed untried pair"
                    elif args.window_days != window:
                        error = f"window_days must be {window}"
                    else:
                        # Results are newest-first, so a wider window's first pages repeat what was already read:
                        # continue after the last page fetched for this title and place (seen live: 0 new ads otherwise).
                        # Only skip pages that were full: a short page means the older window was exhausted there.
                        full = [a.page for a in state["attempts"] if a.returned >= PER_PAGE
                                and norm(a.title) == norm(args.title) and norm(a.location) == norm(args.location)]
                        return {"query": args, "call_id": tc[0].get("id") or str(uuid.uuid4()),
                                "page_no": max(full, default=0) + 1, "model_calls": state["model_calls"] + calls}
                except Exception as exc:
                    error = f"invalid arguments: {safe_error(exc, SearchArgs)}"
            messages = messages + [msg, HumanMessage(f"Invalid tool call: {error}. Call search_jobs once with allowed values.")]
        return failure(f"Model could not choose a valid search ({error}).", calls)

    def route_choose(state: ScoutState) -> str:
        return "fetch" if state["query"] is not None else "aggregate"

    def fetch(state: ScoutState) -> dict:
        q, req = state["query"], state["request"]
        try:
            msg = tool_for(req.country).invoke({"name": "search_jobs", "id": state["call_id"], "type": "tool_call",
                                                "args": q.model_dump() | {"page": state["page_no"]}})
            page = msg.artifact
        except Exception as exc:  # the adapter returns errors as data; anything else is a bug, so stop safely
            page = PageResult(fatal=True, tries=0, error=f"Job search tool failed ({type(exc).__name__}).")
        outcome = ("fatal_error" if page.fatal else "transient_error" if page.error
                   else "ok" if page.rows else "empty")
        attempt = Attempt(round=state["round_index"], title=q.title, location=q.location, window_days=q.window_days,
                          page=state["page_no"], at=clock(), tries=page.tries, returned=len(page.rows) + page.invalid,
                          provider_count=page.provider_count, outcome=outcome, error=page.error, invalid=page.invalid)
        return {"page": page, "attempts": state["attempts"] + [attempt]}

    def normalize(state: ScoutState) -> dict:
        from .jobs import dedupe
        page, req, now = state["page"], state["request"], state["as_of"]
        window = state["query"].window_days
        accepted_places = {norm(l) for l in place_names(req.location)}
        # Adzuna's city search also returns nearby areas (seen live: Austin -> Tarrytown, Bee Cave). Accept those only
        # inside the same state/region as the exact matches; they are disclosed in the brief.
        known = list(page.rows) + list(state["postings"].values())
        regions = [r.area[1] for r in known if len(r.area) > 1 and place_parts(r, "city") & accepted_places]
        home = norm(max(set(regions), key=regions.count)) if regions else None  # no exact match seen -> no nearby rule
        rnd_attempt = len(state["attempts"]) - 1
        results = dict(state["results"])
        in_scope: list[Posting] = []
        out = 0
        for row in page.rows:
            reason = None
            if row.created and not (now - timedelta(days=window) <= row.created <= now):
                reason = "outside date window" if row.created < now else "dated in the future"
            elif req.scope != "country":
                exact = place_parts(row, req.scope) & accepted_places
                nearby = req.scope == "city" and home and len(row.area) > 1 and norm(row.area[1]) == home
                if not (exact or nearby):
                    reason = "location does not match the requested area"
            if reason:
                out += 1
                if row.id not in results:
                    results[row.id] = AdEvidence(id=row.id, decision="out_of_scope", reason=reason)
            else:
                in_scope.append(row.model_copy(update={"attempt": rnd_attempt}))
        new, seen, dups = dedupe(in_scope, state["seen"])
        attempts = list(state["attempts"])
        attempts[-1] = attempts[-1].model_copy(update={"duplicates": dups, "out_of_scope": out, "new_unique": len(new)})
        postings = dict(state["postings"]) | {p.id: p for p in new}
        return {"pending": new, "seen": seen, "postings": postings, "results": results,
                "attempts": attempts, "page": page.model_copy(update={"rows": []})}

    def dispatch(state: ScoutState):
        """Fan out one Send per batch of new ads so batches are analysed in parallel (LangGraph Send API)."""
        pending = sorted(state["pending"], key=lambda p: p.id)
        batches = [pending[i:i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)]
        if not batches:
            return "merge"
        left = max(0, MODEL_CALL_CEILING - state["model_calls"])
        per = 2 if left >= 2 * len(batches) else 1  # a repair attempt only if the budget covers it for every batch
        req = state["request"]
        constraints = " ".join(f"Required {k}: {v}." for k, v in
                               (("seniority", req.seniority), ("work mode", req.work_mode)) if v)
        system = ANALYSE.format(role=req.role, location=req.location, constraints=constraints)
        return [Send("analyse", {"index": i, "batch": b, "system": system, "budget": per if i < left // per else 0})
                for i, b in enumerate(batches)]

    def analyse(job: dict) -> dict:
        """One batch of at most 10 ads. Runs in parallel with other batches; returns its own records only."""
        batch: list[Posting] = job["batch"]
        texts = {p.id: f"{p.title}\n{p.description}" for p in batch}
        ids = set(texts)
        if job["budget"] <= 0:
            return {"batch_out": [{"index": job["index"], "calls": 0, "note": None, "results": {
                p.id: AdEvidence(id=p.id, decision="unknown", reason="model call budget reached") for p in batch}}]}

        def check(r: BatchResult) -> Optional[str]:
            got = [a.id for a in r.ads]
            if set(got) != ids or len(got) != len(ids):
                return f"return exactly one record per id; missing {sorted(ids - set(got))}, unexpected {sorted(set(got) - ids)}"
            return None  # quotes are checked per ad below: one bad quote downgrades that ad, not the batch

        data = [{"id": p.id, "title": p.title, "company": p.company, "location": p.location,
                 "text": p.description[:SNIPPET_CHARS]} for p in batch]
        res, err, n = structured(model, BatchResult, job["system"], data, check, budget=job["budget"])
        if res is None:
            return {"batch_out": [{"index": job["index"], "calls": n,
                                   "note": f"{len(batch)} ads could not be analysed and are marked unknown ({err}).",
                                   "results": {p.id: AdEvidence(id=p.id, decision="unknown", reason="analysis failed")
                                               for p in batch}}]}
        results = {}
        for a in res.ads:
            skills = list(dict.fromkeys(canonical(s) for s in a.skills if norm(s) and mentioned(s, texts[a.id])))
            # Pay counts as stated only with a verbatim quote that states an amount ("competitive salary" is not pay).
            pay = a.pay_span if quote_in(a.pay_span, texts[a.id]) and is_pay_quote(a.pay_span) else None
            decision, reason = a.decision, a.fit_span
            if decision == "relevant" and not quote_in(a.fit_span, texts[a.id]):
                decision, reason = "unknown", "relevance not supported by a quote from the ad"
            results[a.id] = AdEvidence(id=a.id, decision=decision, reason=reason, skills=skills, pay_span=pay)
        return {"batch_out": [{"index": job["index"], "calls": n, "note": None, "results": results}]}

    def merge(state: ScoutState) -> dict:
        """Join point after the parallel batches: merge by ad id (never by averaging batch statistics)."""
        outs = sorted(state.get("batch_out") or [], key=lambda o: o["index"])
        results = dict(state["results"])
        for o in outs:
            results.update(o["results"])
        return {"results": results, "pending": [], "batch_out": None,
                "model_calls": state["model_calls"] + sum(o["calls"] for o in outs),
                "notes": [o["note"] for o in outs if o["note"]]}

    def decide(state: ScoutState) -> dict:
        """Enough relevant postings? Compute the next step; the conditional edge only reads it."""
        relevant = sum(r.decision == "relevant" for r in state["results"].values())
        page, last = state["page"], state["attempts"][-1]
        round_pages = sum(a.round == state["round_index"] and a.page > 0 for a in state["attempts"])
        more_pages = (last.returned >= PER_PAGE and last.new_unique > 0 and round_pages < PAGES_PER_ROUND
                      and len(state["attempts"]) < MAX_LOGICAL_PAGES)
        more_rounds = (state["round_index"] < MAX_ROUNDS - 1 and len(state["attempts"]) < MAX_LOGICAL_PAGES
                       and next_window(state) is not None)
        unread = unconsumed_pages(state["attempts"])
        target_ = state["target"]
        if relevant >= target_:
            return {"next_step": "aggregate", "truncated": more_rounds or unread, "target_reached": True,
                    "stop_reason": f"Reached the target of {target_} relevant ads."}
        if page.fatal:
            return {"next_step": "aggregate", "truncated": unread, "stop_reason": f"Job search stopped: {page.error}"}
        if page.error:  # transient failure after retry: never broaden to bypass a provider problem
            return {"next_step": "aggregate", "truncated": unread, "stop_reason": f"Job search interrupted: {page.error}"}
        if more_pages:
            return {"next_step": "fetch", "page_no": state["page_no"] + 1}
        if more_rounds:
            return {"next_step": "broaden"}
        return {"next_step": "aggregate", "truncated": unread,
                "stop_reason": f"Found {relevant} relevant ads, short of the {target_} target after "
                               f"{state['round_index']} broadening retries."}

    def broaden(state: ScoutState) -> dict:
        # Retry 1 tries an untried title/alias at 30 days; if none is left, or on retry 2, widen to 60 days.
        rnd = state["round_index"] + 1
        window = next_window(state)
        what = "another approved title or alias" if window == 30 else "a 60-day window"
        return {"round_index": rnd, "window": window, "page_no": 1, "query": None,
                "notes": [f"Broadening retry {rnd}: {what}."]}

    def aggregate(state: ScoutState) -> dict:
        return {"metrics": analysis.compute_metrics(state)}

    def compare_jd(state: ScoutState) -> dict:
        """Optional stretch: compare the client's draft ad with the same evidence. Never blocks the brief."""
        from .jd import JD_PROMPT, MAX_JD_CHARS, JDExtract, compare_jd as compare
        text, req, m = state["jd_text"], state["request"], state["metrics"]
        extract, calls = None, 0
        if len(text) <= MAX_JD_CHARS and state["model_calls"] < MODEL_CALL_CEILING:
            extract, _, calls = structured(model, JDExtract, JD_PROMPT, {"job_description": text},
                                           budget=MODEL_CALL_CEILING - state["model_calls"])
        titles = {i: p.title for i, p in state["postings"].items()}
        # Compare the distinguishing words ("Data" in Data Analyst), not generic role nouns ("Analyst" matches anything).
        generic = {"senior", "junior", "lead", "principal", "staff", "the", "and", "analyst", "engineer", "manager",
                   "developer", "specialist", "associate", "consultant", "officer", "executive", "assistant", "head"}
        def words(t: str) -> set[str]:
            all_ = set(re.findall(r"[a-z]{2,}", norm(t)))
            return (all_ - generic) or all_
        if extract and extract.title and not words(extract.title) & set().union(*(words(t) for t in state["plan"].titles)):
            return {"jd_comparison": {"pay": None, "title": None, "skills": None, "notes": [
                "The draft's title does not match the searched role, so it was not compared with this market."]},
                "model_calls": state["model_calls"] + calls}
        result = compare(text, extract, m, titles, COUNTRIES[req.country][1])
        if state["suppress_pay"] and result.pay:
            result = result.model_copy(update={"pay": None, "notes": result.notes + ["Pay comparison suppressed with the brief's pay."]})
        return {"jd_comparison": result.model_dump(mode="json"), "model_calls": state["model_calls"] + calls}

    def compose(state: ScoutState) -> dict:  # ponytail: fallback_calls is per graph instance; the Streamlit app shares one graph, so its count is process-wide
        used = getattr(model, "fallback_calls", 0)
        if used:
            state = state | {"notes": state["notes"] + [f"Fallback model answered {used} call(s) while the primary was overloaded."]}
        try:
            b = brief.build_brief(state, state["metrics"], str(getattr(model, "model", "unknown")), state["target"] or target)
        except ValueError as exc:  # an invariant failed: block the export rather than ship a misleading brief
            return {"brief": None, "status": "failed", "stop_reason": f"Brief failed its consistency checks: {str(exc)[:200]}"}  # our own messages: ids only
        return {"brief": b.model_dump(mode="json"), "status": b.status}

    g = StateGraph(ScoutState)
    for name, fn in [("interpret", interpret), ("clarify", clarify), ("explain_stop", explain_stop), ("plan", plan),
                     ("approve_plan", approve_plan), ("choose", choose), ("fetch", fetch), ("normalize", normalize),
                     ("analyse", analyse), ("merge", merge),
                     ("decide", decide), ("broaden", broaden), ("aggregate", aggregate), ("compare_jd", compare_jd), ("compose", compose)]:
        g.add_node(name, fn)
    g.add_edge(START, "interpret")
    g.add_conditional_edges("interpret", route_intake, ["plan", "clarify", "explain_stop"])
    g.add_edge("clarify", "interpret")
    g.add_edge("explain_stop", END)
    g.add_conditional_edges("plan", lambda s: "approve_plan" if s.get("review_plan") else "choose",
                            ["approve_plan", "choose"])
    g.add_conditional_edges("approve_plan", lambda s: END if s["status"] == "cancelled" else "choose", ["choose", END])
    g.add_conditional_edges("choose", route_choose, ["fetch", "aggregate"])
    g.add_edge("fetch", "normalize")
    g.add_conditional_edges("normalize", dispatch, ["analyse", "merge"])  # one parallel Send per batch
    g.add_edge("analyse", "merge")
    g.add_edge("merge", "decide")
    g.add_conditional_edges("decide", lambda s: s["next_step"], ["fetch", "broaden", "aggregate"])
    g.add_edge("broaden", "choose")
    g.add_conditional_edges("aggregate", lambda s: "compare_jd" if s.get("jd_text") and s["metrics"]["n"] else "compose",
                            ["compare_jd", "compose"])
    g.add_edge("compare_jd", "compose")
    g.add_edge("compose", END)
    # Explicit allowlist: the checkpointer may restore only our own state models on resume (no arbitrary types).
    allowed = [("scout.schemas", n) for n, v in vars(schemas).items()
               if isinstance(v, type) and issubclass(v, BaseModel) and v.__module__ == "scout.schemas"]
    saver = checkpointer or InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))
    return g.compile(checkpointer=saver, store=store if store is not None else InMemoryStore())
