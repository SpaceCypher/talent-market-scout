"""Routing, pause/resume and loop-bound tests with a scripted model and fake jobs client. No keys, no network."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout.graph import build_graph, entry_state
from scout.jobs import make_search_tool
from scout.schemas import (
    AdJudgement, BatchResult, HiringRequest, IntakeDecision, PageResult, PlanProposal, Posting, Question,
)

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    import scout.prompts
    monkeypatch.setattr(scout.prompts, "TRANSIENT_DELAYS", (0.0, 0.0))


class Runnable:
    def __init__(self, fn):
        self.fn = fn

    def invoke(self, messages):
        return self.fn(messages)


class FakeModel:
    """Scripted stand-in for ChatGoogleGenerativeAI: same two entry points the graph uses."""
    model = "fake-model"

    def __init__(self, intake, relevant=lambda p: True, tool_args=None, variants=(), skills=("SQL", "Postgres"),
                 fit=lambda a: a["title"], pay_span=None):
        self.intake, self.relevant, self.tool_args, self.variants = intake, relevant, tool_args, list(variants)
        self.skills, self.fit, self.pay_span = list(skills), fit, pay_span
        self.calls: list[str] = []

    def with_structured_output(self, schema):
        def run(messages):
            self.calls.append(schema.__name__)
            data = json.loads(messages[1].content.removeprefix("<data>\n").removesuffix("\n</data>"))
            if schema is IntakeDecision:
                return self.intake(data)
            if schema is PlanProposal:
                return PlanProposal(titles=[data["role"]] + self.variants, rationale="same role")
            if schema is BatchResult:
                return BatchResult(ads=[AdJudgement(id=a["id"], decision="relevant" if self.relevant(a) else "irrelevant",
                                                    fit_span=self.fit(a), skills=self.skills, pay_span=self.pay_span)
                                        for a in data])
            raise AssertionError(schema)
        return Runnable(run)

    def bind_tools(self, tools):
        def run(messages):
            self.calls.append("choose")
            data = json.loads(messages[1].content.removeprefix("<data>\n").removesuffix("\n</data>"))
            opt = data["allowed_untried"][0]
            default = {"title": opt["title"], "location": opt["location"], "window_days": data["window_days"]}
            args = self.tool_args(len(self.calls), default) if callable(self.tool_args) else self.tool_args or default
            return AIMessage("", tool_calls=[{"name": "search_jobs", "args": args, "id": f"c{len(self.calls)}"}])
        return Runnable(run)


class FakeClient:
    """Returns `per_page` rows per call; ids depend on query so broadening finds new ads unless `repeat`."""

    def __init__(self, rows_per_page=50, title="Data Analyst", place=("India", "Karnataka", "Bangalore"), repeat=False,
                 invalid=0, description=None):
        self.rows, self.title, self.place, self.repeat = rows_per_page, title, place, repeat
        self.invalid, self.description = invalid, description
        self.calls: list[tuple] = []

    def search(self, country, title, location, window_days, page, per_page=50):
        self.calls.append((title, location, window_days, page))
        key = "same" if self.repeat else f"{title}-{location}-{window_days}-{page}"
        rows = [Posting(id=f"{key}-{i}", source_ref=f"https://www.adzuna.in/land/ad/{key}-{i}", title=self.title,
                        company=f"Co {i % 20}", location=self.place[-1], area=list(self.place),
                        created=NOW - timedelta(days=i % 25), description=self.description or f"{self.title} role. SQL and Postgres.",
                        pay_low=600000 + i * 1000, pay_high=900000 + i * 1000, pay_currency="INR", pay_period="year",
                        salary_is_predicted=False)
                for i in range(self.rows)]
        return PageResult(rows=rows, provider_count=1234, invalid=self.invalid)


def intake_for(location="Bangalore", currency=None):
    def intake(data):
        return IntakeDecision(status="clear", questions=[], assumptions=["all seniorities"], request=HiringRequest(
            role="Data Analyst", country="in", location=location, scope="city", seniority=None, work_mode=None,
            currency=currency))
    return intake


clear_intake = intake_for()


def texas_intake(data):
    if not data["exchanges"]:
        return IntakeDecision(status="needs_input", request=None, assumptions=[], questions=[
            Question(id="discipline", text="Which kind of engineer?", field="role"),
            Question(id="scope", text="All of Texas or one city?", field="location")])
    answers = data["exchanges"][-1]["answers"]
    assert answers["discipline"] == "Software" and answers["scope"] == "Austin only"
    return IntakeDecision(status="clear", questions=[], assumptions=[], request=HiringRequest(
        role="Software Engineer", country="us", location="Austin", scope="city", seniority=None, work_mode=None, currency=None))


def run(graph, text, thread="t1"):
    cfg = {"configurable": {"thread_id": thread}}
    return graph.invoke(entry_state(text, NOW), cfg), cfg


def make(model, client, target=75):
    return build_graph(model, lambda c: make_search_tool(client, c), clock=lambda: NOW, target=target)


def test_clear_request_skips_pause_and_uses_model_tool_args():
    model, client = FakeModel(clear_intake), FakeClient()
    out, _ = run(make(model, client), "Data Analyst, Bangalore")
    assert "__interrupt__" not in out
    assert model.calls[0] == "IntakeDecision" and model.calls.count("IntakeDecision") == 1
    assert client.calls[0] == ("Data Analyst", "Bangalore", 30, 1)  # exactly what the model chose
    assert out["status"] == "complete" and out["brief"]["status"] == "complete"
    assert out["brief"]["run_notes"]["questions_and_answers"] == []
    assert len(client.calls) == 2  # 2 full pages -> 100 relevant >= 75, stop


def test_ambiguous_request_pauses_before_any_search_and_resumes_same_thread():
    model = FakeModel(texas_intake)
    client = FakeClient(title="Software Engineer", place=("US", "Texas", "Travis County", "Austin"))
    graph = make(model, client)
    out, cfg = run(graph, "Engineer, Texas")
    assert [q["id"] for q in out["__interrupt__"][0].value["questions"]] == ["discipline", "scope"]
    snap = graph.get_state(cfg)
    assert snap.next == ("clarify",) and client.calls == [] and snap.values["attempts"] == []

    out = graph.invoke(Command(resume={"discipline": "Software", "scope": "Austin only", "bogus": "x"}), cfg)
    assert out["status"] == "complete"
    assert out["exchanges"][0].answers == {"discipline": "Software", "scope": "Austin only"}  # unknown ids dropped
    assert all(c[1] == "Austin" for c in client.calls)
    qa = out["brief"]["run_notes"]["questions_and_answers"]
    assert [q["answer"] for q in qa] == ["Software", "Austin only"]


def test_unresolved_after_two_rounds_stops_without_search():
    always_vague = lambda d: IntakeDecision(status="needs_input", request=None, assumptions=[],
                                            questions=[Question(id="role", text="Which role?", field="role")])
    client = FakeClient()
    graph = make(FakeModel(always_vague), client)
    out, cfg = run(graph, "anything")
    out = graph.invoke(Command(resume={"role": "dunno"}), cfg)
    out = graph.invoke(Command(resume={"role": "something"}), cfg)
    assert out["status"] == "failed" and "Try e.g." in out["stop_reason"]
    assert client.calls == [] and out.get("brief") is None


def test_cancel_stops():
    cancel = lambda d: IntakeDecision(status="cancel", request=None, questions=[], assumptions=[])
    out, _ = run(make(FakeModel(cancel), FakeClient()), "never mind")
    assert out["status"] == "cancelled"


def test_irrelevant_pages_broaden_at_most_twice_and_disclose_shortfall():
    client = FakeClient()
    model = FakeModel(clear_intake, relevant=lambda a: False, variants=["Data Analytics Specialist"])
    out, _ = run(make(model, client), "Data Analyst, Bangalore")
    assert out["round_index"] == 2 and len(client.calls) == 6  # 3 rounds x 2 pages, then hard stop
    assert [c[2] for c in client.calls[::2]] == [30, 30, 60]
    assert len({c[:3] for c in client.calls}) == 3  # each round is a different query
    assert out["brief"]["status"] == "no_matches"


def test_no_broadening_round_without_an_untried_search():
    client = FakeClient(place=("India", "Telangana", "Hyderabad"))  # no reviewed alias: one place, one title
    out, _ = run(make(FakeModel(intake_for("Hyderabad"), relevant=lambda a: False), client), "Data Analyst, Hyderabad")
    assert out["round_index"] == 1 and {c[2] for c in client.calls} == {30, 60}
    assert not any("retry 2" in n for n in out["notes"])


def test_repeated_pages_terminate():
    client = FakeClient(repeat=True)
    out, _ = run(make(FakeModel(clear_intake, relevant=lambda a: False), client), "Data Analyst, Bangalore")
    assert len(client.calls) <= 6
    assert out["status"] in ("no_matches", "partial", "failed")


def test_invalid_tool_call_is_rejected_before_http():
    model = FakeModel(clear_intake, tool_args={"title": "Plumber", "location": "Mumbai", "window_days": 30})
    client = FakeClient()
    out, _ = run(make(model, client), "Data Analyst, Bangalore")
    assert client.calls == [] and model.calls.count("choose") == 2  # one repair, then stop
    assert out["brief"]["status"] == "failed" and "valid search" in out["stop_reason"]


def test_threads_are_isolated():
    graph = make(FakeModel(texas_intake), FakeClient(title="Software Engineer", place=("US", "Texas", "Austin")))
    _, cfg_a = run(graph, "Engineer, Texas", "a")
    _, cfg_b = run(graph, "Engineer, Texas", "b")
    graph.invoke(Command(resume={"discipline": "Software", "scope": "Austin only"}), cfg_a)
    assert graph.get_state(cfg_b).next == ("clarify",)
    assert graph.get_state(cfg_b).values["exchanges"] == []


def test_small_market_partial_with_next_search():
    client = FakeClient(rows_per_page=12)
    out, _ = run(make(FakeModel(clear_intake), client), "Data Analyst, Bangalore")
    b = out["brief"]
    assert b["status"] == "partial" and b["recommendations"]["next_search"] == "Data Analyst, Karnataka statewide"
    # every insight's numbers resolve to exported relevant evidence
    relevant = {e["id"] for e in b["evidence"] if e["decision"] == "relevant"}
    assert all(set(i["evidence_ids"]) <= relevant for i in b["insights"])


# ---------- regressions from the Codex review ----------

def test_tool_choice_failure_after_results_is_failed_not_no_matches():
    tool_args = lambda n, d: d if n <= 3 else {"title": "Plumber", "location": "Mumbai", "window_days": 30}
    client = FakeClient(rows_per_page=10)
    out, _ = run(make(FakeModel(clear_intake, relevant=lambda a: False, tool_args=tool_args), client), "x")
    assert out["brief"]["status"] == "failed"


def test_aliases_come_from_reviewed_table_and_other_cities_are_out_of_scope():
    from scout.graph import place_names
    assert place_names("Bangalore") == ["Bangalore", "Bengaluru"] and place_names("Hyderabad") == ["Hyderabad"]
    client = FakeClient(rows_per_page=10, place=("India", "Maharashtra", "Mumbai"))
    out, _ = run(make(FakeModel(clear_intake), client), "Data Analyst, Bangalore")
    assert out["brief"]["metrics"]["n"] == 0 and out["brief"]["run_notes"]["accounting"]["out_of_scope"] > 0
    assert all(c[1] in ("Bangalore", "Bengaluru") for c in client.calls)


def test_foreign_currency_asks_first_and_suppresses_pay_when_declined():
    client = FakeClient(rows_per_page=12)
    graph = make(FakeModel(intake_for(currency="USD")), client)
    out, cfg = run(graph, "Data Analyst, Bangalore, pay in USD")
    assert out["__interrupt__"][0].value["questions"][0]["id"] == "currency" and client.calls == []
    out = graph.invoke(Command(resume={"currency": "no"}), cfg)
    b = out["brief"]
    assert b["recommendations"]["salary_band"] is None and "compensation" not in b["metrics"]
    assert not any(i["dimension"].startswith("pay") for i in b["insights"])


def test_foreign_currency_accepted_keeps_pay():
    graph = make(FakeModel(intake_for(currency="USD")), FakeClient(rows_per_page=12))
    out, cfg = run(graph, "x")
    out = graph.invoke(Command(resume={"currency": "yes"}), cfg)
    assert out["brief"]["recommendations"]["salary_band"] is not None


def test_unread_full_pages_mark_truncation_so_outlook_is_not_favourable():
    model = FakeModel(clear_intake, relevant=lambda a: a["id"].endswith("-0"), variants=["Data Analytics Specialist"])
    out, _ = run(make(model, FakeClient()), "x")
    assert out["metrics"]["retrieval"]["truncated"] is True
    assert out["brief"]["outlook"]["label"] != "Favourable"


def test_malformed_rows_count_toward_page_size_and_raw():
    client = FakeClient(rows_per_page=49, invalid=1)
    out, _ = run(make(FakeModel(clear_intake, relevant=lambda a: False), client), "x")
    assert client.calls[1][3] == 2  # a 49+1 page is still full, so page 2 is fetched
    acc = out["brief"]["run_notes"]["accounting"]
    assert acc["raw"] == 50 * len(client.calls) and acc["invalid"] == len(client.calls)


def test_skill_validation_is_whole_token():
    client = FakeClient(rows_per_page=12, description="Data Analyst role using JavaScript and C++.")
    out, _ = run(make(FakeModel(clear_intake, skills=["Java", "C", "JavaScript", "C++"]), client), "x")
    skills = {e["id"]: e["skills"] for e in out["brief"]["evidence"]}
    assert all(s == ["JavaScript", "C++"] for s in skills.values())


def test_structured_respects_budget_and_sanitizes_errors():
    from scout.prompts import safe_error, structured

    class Boom:
        calls = 0
        def with_structured_output(self, schema):
            def run(_):
                Boom.calls += 1
                raise RuntimeError("https://api.example.com?app_key=SECRET failed")
            return Runnable(run)

    res, err, calls = structured(Boom(), PlanProposal, "sys", {}, budget=1)
    assert res is None and calls == 1 and Boom.calls == 1
    assert "SECRET" not in err and "http" not in err
    assert "SECRET" not in safe_error(RuntimeError("app_key=SECRET"))


def test_evidence_exports_timestamps_and_description_flag():
    out, _ = run(make(FakeModel(clear_intake), FakeClient(rows_per_page=12)), "x")
    e = out["brief"]["evidence"][0]
    assert e["created_utc"].endswith("+00:00") and e["has_description"] is True


def test_declined_currency_strips_pay_from_evidence():
    graph = make(FakeModel(intake_for(currency="USD")), FakeClient(rows_per_page=12))
    out, cfg = run(graph, "x")
    out = graph.invoke(Command(resume={"currency": "INR is unacceptable"}), cfg)
    assert all(e["pay_low"] is None and e["annual_midpoint"] is None for e in out["brief"]["evidence"])


def test_currency_answer_parsing():
    from scout.graph import accepts
    assert accepts("yes", "INR") and accepts("INR is fine", "INR") and accepts("ok", "INR")
    assert not any(accepts(a, "INR") for a in ["INR is unacceptable", "no", "not ok", "yes but not INR", "maybe", "dont"])


def test_validation_errors_never_echo_unknown_keys():
    from pydantic import ValidationError
    from scout.prompts import safe_error
    try:
        PlanProposal.model_validate({"titles": ["a"], "rationale": "r", "app_key=SECRET": 1})
    except ValidationError as exc:
        msg = safe_error(exc, PlanProposal)
    assert "SECRET" not in msg and "extra_forbidden" in msg


def test_city_scope_ignores_state_level_match():
    from scout.graph import place_parts
    albany = Posting(id="1", source_ref="https://x.io/1", title="t", location="Albany, New York",
                     area=["US", "New York", "Albany County", "Albany"])
    assert "new york" not in place_parts(albany, "city") and "new york" in place_parts(albany, "state")


def test_failed_60_day_choice_does_not_claim_60_day_coverage():
    tool_args = lambda n, d: d if d["window_days"] == 30 else {"title": "Plumber", "location": "x", "window_days": 60}
    client = FakeClient(place=("India", "Telangana", "Hyderabad"))
    out, _ = run(make(FakeModel(intake_for("Hyderabad"), relevant=lambda a: False, tool_args=tool_args), client), "x")
    assert out["brief"]["window_days"] == 30 and out["brief"]["status"] == "failed"


def test_city_search_keeps_provider_nearby_areas_in_same_state_and_discloses_them():
    class Mixed(FakeClient):  # like the live Austin page: some rows tagged Austin, most tagged nearby areas
        def search(self, *a, **k):
            r = super().search(*a, **k)
            for i, row in enumerate(r.rows):
                if i % 4 == 0:
                    row.area = ["US", "Texas", "Travis County", "Austin"]
            return r
    client = Mixed(rows_per_page=12, title="Data Analyst", place=("US", "Texas", "Travis County", "Tarrytown"))
    intake = lambda d: IntakeDecision(status="clear", questions=[], assumptions=[], request=HiringRequest(
        role="Data Analyst", country="us", location="Austin", scope="city", seniority=None, work_mode=None, currency=None))
    out, _ = run(make(FakeModel(intake), client), "x")
    b = out["brief"]
    assert b["metrics"]["n"] > 0
    assert any("Tarrytown" in a for a in b["run_notes"]["assumptions"])


def test_provider_outage_is_not_repaired():
    from scout.prompts import structured

    class Busy:
        calls = 0
        def with_structured_output(self, schema):
            def run(_):
                Busy.calls += 1
                raise RuntimeError("503 UNAVAILABLE high demand")
            return Runnable(run)

    res, err, calls = structured(Busy(), PlanProposal, "sys", {})
    assert res is None and Busy.calls == 3 and "try again" in err  # 2 transport retries, no semantic repair


def test_transient_503_then_success_recovers():
    from scout.prompts import structured

    class Flaky:
        calls = 0
        def with_structured_output(self, schema):
            def run(_):
                Flaky.calls += 1
                if Flaky.calls == 1:
                    raise RuntimeError("503 UNAVAILABLE")
                return PlanProposal(titles=["Data Analyst"], rationale="r")
            return Runnable(run)

    res, err, calls = structured(Flaky(), PlanProposal, "sys", {})
    assert res is not None and err is None and Flaky.calls == 2


def test_wider_window_continues_paging_instead_of_rereading_newest_ads():
    client = FakeClient(place=("India", "Telangana", "Hyderabad"))
    out, _ = run(make(FakeModel(intake_for("Hyderabad"), relevant=lambda a: False), client), "x")
    assert [(c[2], c[3]) for c in client.calls] == [(30, 1), (30, 2), (60, 3), (60, 4)]
    assert all(c[1] == "Hyderabad" for c in client.calls)  # aliases are never searched


def test_fallback_model_answers_when_primary_is_overloaded():
    from scout.prompts import FallbackModel

    class Down(FakeModel):
        def with_structured_output(self, schema):
            def run(_):
                raise RuntimeError("503 UNAVAILABLE")
            return Runnable(run)

    model = FallbackModel(Down(clear_intake), FakeModel(clear_intake))
    out, _ = run(make(model, FakeClient(rows_per_page=12)), "Data Analyst, Bangalore")
    assert out["brief"]["status"] in ("partial", "complete") and model.fallback_calls > 0
    assert "fallback" in out["brief"]["run_notes"]["model_id"]
    assert any("Fallback model answered" in a for a in out["brief"]["run_notes"]["assumptions"])


def test_jd_check_runs_only_with_a_draft_and_never_exports_raw_text():
    from scout.jd import JDExtract

    class WithJD(FakeModel):
        def with_structured_output(self, schema):
            if schema is JDExtract:
                return Runnable(lambda m: JDExtract(title="Data Analyst", pay_low=500000, pay_high=700000, currency="INR",
                                                    period="year", pay_span="INR 500000 - 700000 per year"))
            return super().with_structured_output(schema)

    secret_line = "Our unique culture of zebra-striped Fridays"
    jd = f"Data Analyst. {secret_line}. Must know SQL. Pay INR 500000 - 700000 per year."
    graph = make(WithJD(clear_intake), FakeClient())
    out = graph.invoke(entry_state("x", NOW, jd), {"configurable": {"thread_id": "jd"}})
    b = out["brief"]
    c = b["jd_comparison"]
    assert c["pay"]["position"] == "below" and c["title"]["client"]["count"] > 0
    assert any(s["skill"] == "SQL" and s["detected"] for s in c["skills"])
    assert secret_line not in json.dumps(b) and secret_line not in json.dumps(out["metrics"])
    from scout.brief import MarketBrief, to_markdown
    assert "How your ad compares" in to_markdown(MarketBrief.model_validate(b))

    plain, _ = run(make(FakeModel(clear_intake), FakeClient()), "x")
    assert plain["brief"]["jd_comparison"] is None
    assert {k: v for k, v in plain["brief"].items() if k not in ("as_of_utc", "run_notes", "jd_comparison")} == \
           {k: v for k, v in b.items() if k not in ("as_of_utc", "run_notes", "jd_comparison")}  # core brief unchanged


def test_tool_args_match_case_insensitively_and_use_plan_spelling():
    model = FakeModel(clear_intake, tool_args={"title": "data analyst", "location": "BANGALORE", "window_days": 30})
    client = FakeClient()
    run(make(model, client), "x")
    assert client.calls[0][:2] == ("Data Analyst", "Bangalore") and model.calls.count("choose") == 1


def test_tool_crash_is_a_fatal_attempt_not_a_crash():
    class Broken(FakeClient):
        def search(self, *a, **k):
            raise RuntimeError("boom")
    out, _ = run(make(FakeModel(clear_intake), Broken()), "x")
    assert out["brief"]["status"] == "failed" and "tool failed" in out["stop_reason"]


def test_invalid_brief_blocks_export(monkeypatch):
    import scout.brief
    def bad(*a, **k):
        raise ValueError("quartiles out of order")
    monkeypatch.setattr(scout.brief, "build_brief", bad)
    out, _ = run(make(FakeModel(clear_intake), FakeClient()), "x")
    assert out["brief"] is None and out["status"] == "failed" and "consistency" in out["stop_reason"]


# ---------- regressions from the final Codex audit ----------

def test_short_first_page_means_wider_window_restarts_at_page_1():
    client = FakeClient(rows_per_page=12, place=("India", "Telangana", "Hyderabad"))
    run(make(FakeModel(intake_for("Hyderabad"), relevant=lambda a: False), client), "x")
    assert [(c[2], c[3]) for c in client.calls] == [(30, 1), (60, 1)]


def test_city_ads_without_area_do_not_crash():
    class NoArea(FakeClient):
        def search(self, *a, **k):
            r = super().search(*a, **k)
            for row in r.rows:
                row.area = []
            return r
    client = NoArea(rows_per_page=12)
    out, _ = run(make(FakeModel(clear_intake), client), "x")
    assert out["brief"]["metrics"]["n"] == 12 * len(client.calls)  # every ad matched on the display location "Bangalore"


def test_fallback_model_total_calls_are_bounded():
    from scout.prompts import FallbackModel
    calls = {"primary": 0}

    class Down(FakeModel):
        def with_structured_output(self, schema):
            def run_(_):
                calls["primary"] += 1
                raise RuntimeError("503 UNAVAILABLE")
            return Runnable(run_)

    from scout.prompts import structured
    model = FallbackModel(Down(clear_intake), FakeModel(clear_intake))
    res, err, n = structured(model, PlanProposal, "sys", {"role": "Data Analyst", "location": "x"})
    assert res is not None and calls["primary"] == 3 and model.fallback_calls == 1  # 3 primary + 1 fallback, not 12


def test_pay_quote_without_a_number_is_not_disclosure():
    client = FakeClient(rows_per_page=12, description="Data Analyst role. Competitive salary and SQL.")
    client_rows = client
    out, _ = run(make(FakeModel(clear_intake, pay_span="Competitive salary"), client_rows), "x")
    assert all(not e["pay_low"] or e["disclosed"] for e in out["brief"]["evidence"])  # structured pay still counts
    assert all(r.pay_span is None for r in out["results"].values())


def test_relevant_without_supporting_quote_becomes_unknown():
    out, _ = run(make(FakeModel(clear_intake, fit=lambda a: None), FakeClient(rows_per_page=12)), "x")
    assert out["brief"]["metrics"]["n"] == 0 and out["brief"]["status"] == "failed"  # all unknown -> never "no demand"


def test_jd_for_a_different_role_is_not_compared():
    from scout.jd import JDExtract

    class WithJD(FakeModel):
        def with_structured_output(self, schema):
            if schema is JDExtract:
                return Runnable(lambda m: JDExtract(title="Plumber", pay_low=None, pay_high=None, currency=None,
                                                    period=None, pay_span=None))
            return super().with_structured_output(schema)

    out = make(WithJD(clear_intake), FakeClient()).invoke(entry_state("x", NOW, "Plumber wanted. Pipes."),
                                                          {"configurable": {"thread_id": "p"}})
    c = out["brief"]["jd_comparison"]
    assert c["pay"] is c["title"] is c["skills"] is None and "does not match" in c["notes"][0]


def test_future_dated_ads_are_out_of_scope():
    class Future(FakeClient):
        def search(self, *a, **k):
            r = super().search(*a, **k)
            r.rows[0].created = NOW + timedelta(minutes=30)
            return r
    client = Future(rows_per_page=12)
    out, _ = run(make(FakeModel(clear_intake), client), "x")
    assert out["brief"]["metrics"]["n"] == 11 * len(client.calls)
    assert out["brief"]["run_notes"]["accounting"]["out_of_scope"] == len(client.calls)


def test_brief_rejects_numbers_that_disagree_with_evidence():
    from pydantic import ValidationError
    from scout.brief import MarketBrief
    out, _ = run(make(FakeModel(clear_intake), FakeClient(rows_per_page=12)), "x")
    b = json.loads(json.dumps(out["brief"]))
    b["metrics"]["compensation"]["median"] += 1000
    b["metrics"]["compensation"]["q3"] += 1000
    with pytest.raises(ValidationError, match="median"):
        MarketBrief.model_validate(b)


def test_recency_insight_present():
    out, _ = run(make(FakeModel(clear_intake), FakeClient(rows_per_page=12)), "x")
    rec = [i for i in out["brief"]["insights"] if i["dimension"] == "recency"][0]
    assert "last 7 days" in rec["statement"] and rec["caveat"]


# ---------- regressions from the Codex verification pass ----------

def test_pay_quote_must_be_money_and_quotes_must_be_real():
    from scout.skills import is_pay_quote, quote_in
    assert not is_pay_quote("Competitive salary, 3 years experience")
    assert all(is_pay_quote(s) for s in ["$120,000 - $150,000", "INR 8-12 LPA", "12 lakhs", "150k", "45 per hour", "₹50000/month"])
    assert not quote_in("   ", "anything") and not quote_in("ab", "abc") and quote_in("Data  Analyst", "senior data analyst role")


def test_jd_generic_role_word_alone_does_not_match():
    from scout.jd import JDExtract

    class WithJD(FakeModel):
        def with_structured_output(self, schema):
            if schema is JDExtract:
                return Runnable(lambda m: JDExtract(title="Financial Analyst", pay_low=None, pay_high=None,
                                                    currency=None, period=None, pay_span=None))
            return super().with_structured_output(schema)

    out = make(WithJD(clear_intake), FakeClient()).invoke(entry_state("x", NOW, "Financial Analyst wanted."),
                                                          {"configurable": {"thread_id": "f"}})
    assert "does not match" in out["brief"]["jd_comparison"]["notes"][0]


def test_fabricated_band_is_rejected():
    from pydantic import ValidationError
    from scout.brief import MarketBrief
    out, _ = run(make(FakeModel(clear_intake), FakeClient(rows_per_page=12)), "x")
    b = json.loads(json.dumps(out["brief"]))
    b["metrics"]["compensation"]["band"] = [1, 2]
    with pytest.raises(ValidationError, match="band"):
        MarketBrief.model_validate(b)


def test_failed_fallback_is_not_counted():
    from scout.prompts import FallbackModel, structured

    class Down(FakeModel):
        def with_structured_output(self, schema):
            def r(_):
                raise RuntimeError("503 UNAVAILABLE")
            return Runnable(r)

    model = FallbackModel(Down(clear_intake), Down(clear_intake))
    res, err, n = structured(model, PlanProposal, "sys", {})
    assert res is None and model.fallback_calls == 0


def test_recency_denominator_is_dated_ads():
    out, _ = run(make(FakeModel(clear_intake), FakeClient(rows_per_page=12)), "x")
    rec = [i for i in out["brief"]["insights"] if i["dimension"] == "recency"][0]
    assert rec["denominator_n"] == out["brief"]["metrics"]["demand"]["dated"]


# ---------- second pause: plan review ----------

def review_run(reply, client=None):
    client = client or FakeClient()
    graph = make(FakeModel(clear_intake, variants=["Data Analytics Specialist"]), client)
    cfg = {"configurable": {"thread_id": "plan"}}
    out = graph.invoke(entry_state("Data Analyst, Bangalore", NOW, review_plan=True), cfg)
    pause = out["__interrupt__"][0].value
    assert pause["kind"] == "plan" and client.calls == []  # nothing fetched before approval
    assert pause["plan"]["titles"] == ["Data Analyst", "Data Analytics Specialist"] and pause["plan"]["target"] == 75
    return graph.invoke(Command(resume=reply), cfg), client, graph, cfg


def test_plan_review_approve_continues_on_same_thread():
    out, client, *_ = review_run({"action": "approve"})
    assert client.calls and out["brief"]["status"] == "complete"
    assert any(q["answer"] == "approved" for q in out["brief"]["run_notes"]["questions_and_answers"])


def test_plan_review_edit_changes_titles_and_target():
    out, client, *_ = review_run({"action": "edit", "titles": ["BI Analyst", "BI Analyst", " "], "target": 20})
    assert {c[0] for c in client.calls} == {"BI Analyst"} and out["target"] == 20
    assert out["brief"]["run_notes"]["target"] == 20 and "Reached the target of 20" in out["stop_reason"]


def test_plan_review_cancel_stops_without_search():
    out, client, graph, cfg = review_run({"action": "cancel"})
    assert client.calls == [] and out["status"] == "cancelled" and out.get("brief") is None


def test_plan_review_off_by_default_goes_straight_through():
    out, _ = run(make(FakeModel(clear_intake), FakeClient()), "x")
    assert "__interrupt__" not in out and out["brief"]


# ---------- parallel batches with Send ----------

def test_batches_fan_out_with_send_and_merge_by_id():
    graph = make(FakeModel(clear_intake), FakeClient(rows_per_page=50))
    nodes = graph.get_graph().nodes
    assert "analyse" in nodes and "merge" in nodes
    seen_batches = []
    cfg = {"configurable": {"thread_id": "send"}}
    for chunk in graph.stream(entry_state("x", NOW), cfg, stream_mode="updates"):
        if "analyse" in chunk:
            seen_batches.append(len(chunk["analyse"]["batch_out"][0]["results"]))
    out = graph.get_state(cfg).values
    assert seen_batches == [10] * 10  # 2 pages x 50 ads -> 10 parallel batches of 10
    assert out["metrics"]["n"] == 100 and out["batch_out"] == []  # merged, then reset


def test_parallel_batches_respect_the_model_call_ceiling():
    import scout.graph as sg
    old = sg.MODEL_CALL_CEILING
    sg.MODEL_CALL_CEILING = 5  # intake + plan + choose = 3 calls, leaving 2 for 5 batches
    try:
        out, _ = run(make(FakeModel(clear_intake), FakeClient(rows_per_page=50)), "x")
    finally:
        sg.MODEL_CALL_CEILING = old
    reasons = [r.reason for r in out["results"].values() if r.decision == "unknown"]
    assert reasons.count("model call budget reached") >= 30 and out["model_calls"] <= 5


# ---------- long-term memory with a LangGraph Store ----------

def test_store_remembers_currency_and_answer_across_runs():
    from langgraph.store.memory import InMemoryStore
    store = InMemoryStore()
    asked = {"currency": "USD"}
    intake = lambda d: intake_for(currency=asked["currency"])(d)
    client = FakeClient(rows_per_page=12)
    graph = build_graph(FakeModel(intake), lambda c: make_search_tool(client, c), clock=lambda: NOW, store=store)

    cfg1 = {"configurable": {"thread_id": "r1", "user_id": "csm-1"}}
    out = graph.invoke(entry_state("Data Analyst, Bangalore, pay in USD", NOW), cfg1)
    assert out["__interrupt__"][0].value["questions"][0]["id"] == "currency"
    graph.invoke(Command(resume={"currency": "yes"}), cfg1)
    assert store.get(("preferences", "csm-1"), "currency").value == {"currency": "USD", "local_ok": {"USD->INR": True}}

    asked["currency"] = None  # run 2: the user does not mention currency at all
    out2 = graph.invoke(entry_state("Data Analyst, Bangalore", NOW), {"configurable": {"thread_id": "r2", "user_id": "csm-1"}})
    assert "__interrupt__" not in out2  # remembered preference and answer: no question this time
    notes = " ".join(out2["notes"])
    assert "saved currency preference (USD)" in notes and "saved answer" in notes
    assert out2["brief"]["recommendations"]["salary_band"] is not None

    out3 = graph.invoke(entry_state("Data Analyst, Bangalore", NOW), {"configurable": {"thread_id": "r3", "user_id": "other"}})
    assert "saved" not in " ".join(out3["notes"])  # memory is per user


def test_currency_preference_survives_model_reinterpretation():
    from langgraph.store.memory import InMemoryStore
    store = InMemoryStore()

    def drifting(d):  # first pass reads USD; after the user says "yes" the model re-reads the request as INR
        return intake_for(currency="INR" if d["exchanges"] else "USD")(d)

    graph = build_graph(FakeModel(drifting), lambda c: make_search_tool(FakeClient(rows_per_page=12), c),
                        clock=lambda: NOW, store=store)
    cfg = {"configurable": {"thread_id": "d", "user_id": "u"}}
    graph.invoke(entry_state("Data Analyst, Bangalore, pay in USD", NOW), cfg)
    out = graph.invoke(Command(resume={"currency": "yes"}), cfg)
    assert store.get(("preferences", "u"), "currency").value == {"currency": "USD", "local_ok": {"USD->INR": True}}
    assert out["brief"]["recommendations"]["salary_band"] is not None



def test_user_ids_with_dots_work_and_blank_answers_are_not_remembered():
    from langgraph.store.memory import InMemoryStore
    from scout.graph import user_key
    store = InMemoryStore()
    graph = build_graph(FakeModel(intake_for(currency="USD")), lambda c: make_search_tool(FakeClient(rows_per_page=12), c),
                        clock=lambda: NOW, store=store)
    cfg = {"configurable": {"thread_id": "dot", "user_id": "A.B"}}
    graph.invoke(entry_state("x", NOW), cfg)
    out = graph.invoke(Command(resume={"currency": ""}), cfg)
    assert out["brief"]["recommendations"]["salary_band"] is None  # unclear answer -> pay suppressed this run
    saved = store.get(("preferences", user_key("A.B")), "currency").value
    assert saved == {"currency": "USD"}  # ...but the blank answer is not stored as a permanent "no"


def test_answer_is_not_reused_for_a_different_currency_pair():
    from langgraph.store.memory import InMemoryStore
    store = InMemoryStore()

    def switching(d):  # first reads USD for India; after the answer the model re-reads it as a US request in EUR
        if not d["exchanges"]:
            return intake_for(currency="USD")(d)
        return IntakeDecision(status="clear", questions=[], assumptions=[], request=HiringRequest(
            role="Data Analyst", country="us", location="Austin", scope="city", seniority=None, work_mode=None,
            currency="EUR"))

    graph = build_graph(FakeModel(switching), lambda c: make_search_tool(
        FakeClient(rows_per_page=12, place=("US", "Texas", "Austin")), c), clock=lambda: NOW, store=store)
    cfg = {"configurable": {"thread_id": "pair", "user_id": "u"}}
    graph.invoke(entry_state("x", NOW), cfg)
    out = graph.invoke(Command(resume={"currency": "yes"}), cfg)
    assert out["__interrupt__"][0].value["questions"][0]["text"].count("USD OK")  # asked again about EUR->USD
    saved = store.get(("preferences", "u"), "currency").value
    assert "EUR->USD" not in saved.get("local_ok", {})  # the INR answer was never applied to EUR->USD
