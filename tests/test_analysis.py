import json
from datetime import datetime, timedelta, timezone

import pytest

from scout.analysis import compute_metrics, confidence, percentile
from scout.schemas import AdEvidence, Attempt, HiringRequest, Posting

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
ROLE = "Data Analyst"


def attempt(**changes):
    fields = dict(round=0, title=ROLE, location="Austin", window_days=30, page=1,
                  at=NOW, tries=1, returned=0, outcome="ok")
    return Attempt(**(fields | changes))


def sample(n, employers=1, truncated=False, target_reached=None):
    request = HiringRequest(role=ROLE, country="us", location="Austin", scope="city",
                            seniority=None, work_mode=None, currency=None)
    postings = {}
    results = {}
    for index in reversed(range(n)):
        key = str(index)
        postings[key] = Posting(id=key, source_ref=key, title=ROLE, created=NOW,
                                company=f"Company {index % employers}", description="PostgreSQL")
        results[key] = AdEvidence(id=key, decision="relevant")
    return dict(as_of=NOW, request=request, postings=postings, results=results,
                attempts=[attempt(returned=n)], truncated=truncated,
                target_reached=truncated if target_reached is None else target_reached)


def test_percentile():
    values = [140000, 60000, 80000, 100000, 120000]
    assert [percentile(values, p) for p in (0.25, 0.5, 0.75)] == [80000, 100000, 120000]
    assert percentile([10, 20], 0.25) == 12.5
    assert values[0] == 140000


@pytest.mark.parametrize("support,coverage,n,label", [
    (9, 1, 9, "Low"), (10, .5, 10, "Medium"), (29, .8, 40, "Medium"),
    (30, .8, 40, "High"), (30, .79, 40, "Medium"), (10, .49, 40, "Low"),
    (30, None, 40, "Low"),
])
def test_confidence(support, coverage, n, label):
    assert confidence(support, coverage, n, [])["label"] == label


def test_caps():
    result = confidence(30, .8, 40, ["first", "second"])
    assert result["label"] == "Medium"
    assert "first" in result["reason"] and "second" in result["reason"]
    assert confidence(2, 1, 2, ["cap"])["label"] == "Low"


def test_worked_example():
    state = sample(6)
    for key, ad in state["postings"].items():
        midpoint = 60000 + 20000 * int(key)
        ad.pay_low, ad.pay_high = midpoint - 5000, midpoint + 5000
        ad.pay_currency, ad.pay_period = "USD", "year"
        ad.salary_is_predicted = key == "5"
    state["results"]["0"].skills = ["Postgres", "PostgreSQL"]
    state["results"]["1"].skills = ["postgres"]
    metrics = compute_metrics(state)
    pay = metrics["compensation"]
    assert pay["disclosure_rate"] == 5 / 6
    assert pay["disclosed_ids"] == pay["comparable_ids"] == list("01234")
    assert pay["predicted_only"] == 1
    assert pay["median"] == 100000 and pay["band"] == [80000, 120000]
    assert pay["confidence"]["label"] == "Low"
    assert "fewer than 10 relevant ads" in pay["confidence"]["reason"]
    assert metrics["skills"]["top"] == [
        {"skill": "PostgreSQL", "count": 2, "share": 2 / 6, "ids": ["0", "1"]}]
    assert metrics["outlook"]["label"] == "Favourable"
    json.dumps(metrics, allow_nan=False)


def test_pay_eligibility_and_conversions():
    state = sample(11)
    state["request"].country = "in"
    ads = state["postings"]
    for ad in ads.values():
        ad.pay_low = ad.pay_high = 50
        ad.pay_currency, ad.pay_period, ad.salary_is_predicted = "INR", "year", False
    ads["0"].salary_is_predicted = True
    ads["1"].salary_is_predicted = None
    ads["2"].pay_high = None
    ads["3"].pay_low = 60
    ads["4"].pay_low = ads["4"].pay_high = 5000
    ads["4"].pay_period = "month"
    ads["5"].pay_period, ads["5"].contract_time = "hour", "full_time"
    ads["6"].pay_period, ads["6"].contract_time = "hour", "part_time"
    ads["7"].pay_currency = "USD"
    ads["8"].pay_low = ads["8"].pay_high = None
    ads["9"].salary_is_predicted = True
    state["results"]["9"].pay_span = "INR 50"
    ads["10"].pay_low = 0
    metrics = compute_metrics(state)
    pay, rows = metrics["compensation"], metrics["per_ad"]
    assert pay["predicted_only"] == 2 and pay["disclosed"] == 8
    assert rows["9"]["disclosed"] and rows["9"]["annual_midpoint"] is None
    assert pay["excluded"] == {"predicted": 3, "one-sided": 1, "inverted": 1, "currency": 1,
                               "part-time or unknown hours hourly": 1, "no salary": 1, "nonpositive": 1}
    assert pay["comparable_ids"] == ["4", "5"] and pay["conversions"] == 2
    assert rows["4"]["annual_midpoint"] == 60000 and rows["4"]["conversion"] == "monthly x12"
    assert rows["5"]["annual_midpoint"] == 104000 and rows["5"]["conversion"] == "hourly x40x52"
    assert pay["median"] == 82000 and pay["band"] is pay["q1"] is pay["q3"] is None


def test_hard_to_fill_needs_target_reached_not_just_unread_pages():
    result = compute_metrics(sample(25, 23, truncated=True, target_reached=False))["outlook"]
    assert result["label"] == "Competitive"


@pytest.mark.parametrize("n,employers,truncated,label,level", [
    (19, 14, True, "Competitive", "Low"), (19, 15, True, "Hard to fill", "Medium"),
    (19, 5, False, "Favourable", "Low"), (20, 5, False, "Competitive", "Medium"),
    (19, 6, False, "Competitive", "Medium"), (20, 14, True, "Competitive", "Medium"),
    (19, 5, True, "Competitive", "Low"),
])
def test_outlook(n, employers, truncated, label, level):
    result = compute_metrics(sample(n, employers, truncated))["outlook"]
    assert (result["label"], result["confidence"]) == (label, level)
    assert (result["n30"], result["e30"]) == (n, employers)


@pytest.mark.parametrize("error", ["fatal_error", "transient_error"])
def test_failure_precedes_truncation(error):
    state = sample(30, 15, True)
    state["attempts"].append(attempt(outcome=error))
    metrics = compute_metrics(state)
    assert metrics["retrieval"]["failed"] and not metrics["retrieval"]["exhausted"]
    assert metrics["demand"]["confidence"]["label"] == "Medium"
    outlook = metrics["outlook"]
    assert outlook["label"] == "Competitive" and outlook["confidence"] == "Low"
    assert outlook["reason"].startswith("Insufficient evidence for a directional call:")


def test_date_windows_and_coverage():
    state = sample(5, 5)
    ads = state["postings"]
    ads["1"].created = NOW - timedelta(days=7)
    ads["2"].created = NOW - timedelta(days=30)
    ads["3"].created = NOW - timedelta(days=31)
    ads["4"].created = None
    metrics = compute_metrics(state)
    assert metrics["demand"]["recent_share"] == 2 / 4
    assert metrics["demand"]["unknown_dates"] == 1
    assert metrics["outlook"]["evidence_ids"] == ["0", "1", "2"]
    assert metrics["outlook"]["label"] == "Favourable"
    ads["0"].company = None
    outlook = compute_metrics(state)["outlook"]
    assert outlook["label"] == "Competitive" and outlook["confidence"] == "Low"
    assert "Insufficient evidence" in outlook["reason"]


def test_grouping_and_order():
    state = sample(9)
    for index, company in enumerate(["Z Inc.", "z  inc", "Z Inc.", "Alpha", "Alpha", "Alpha",
                                     "Unknown", None, "  "]):
        ad = state["postings"][str(index)]
        ad.company = company
        ad.title = ["Business Analyst", "DATA  ANALYST", "Senior Data Analyst"][index % 3]
    metrics = compute_metrics(state)
    employers = metrics["employers"]
    assert employers["distinct"] == 2 and employers["named"] == 6
    assert employers["confidence"]["coverage"] == 6 / 9
    assert [item["name"] for item in employers["top"]] == ["Alpha", "Z Inc."]
    assert metrics["titles"]["recommended"] == "DATA  ANALYST"
    for field in ("postings", "results"):
        state[field] = dict(reversed(state[field].items()))
    assert compute_metrics(state) == metrics


def test_accounting():
    state = sample(3)
    state["results"]["1"].decision = "unknown"
    state["results"]["2"].decision = "irrelevant"
    state["results"]["x"] = AdEvidence(id="x", decision="out_of_scope")
    state["attempts"] = [attempt(returned=4, provider_count=52, invalid=1, out_of_scope=1),
                         attempt(page=2, returned=1, duplicates=1, provider_count=52),
                         attempt(window_days=60, outcome="empty")]
    metrics = compute_metrics(state)
    assert metrics["accounting"] == dict(raw=5, invalid=1, duplicates=1, out_of_scope=1,
                                          irrelevant=1, unknown=1, relevant=1, assessed=3)
    assert metrics["retrieval"]["window_days"] == 60
    assert metrics["retrieval"]["provider_counts"] == [
        dict(title=ROLE, location="Austin", window_days=30, count=52)]
    assert metrics["demand"]["confidence"]["coverage"] == 2 / 3
    assert metrics["relevant_ids"] == ["0"]


def test_empty():
    state = sample(0)
    state["attempts"] = []
    metrics = compute_metrics(state)
    assert metrics["n"] == 0 and metrics["per_ad"] == {}
    assert metrics["demand"]["recent_share"] is None
    assert metrics["employers"]["confidence"]["coverage"] is None
    assert all(metrics["compensation"][key] is None for key in ("median", "q1", "q3", "band", "disclosure_rate"))
    assert metrics["titles"]["recommended"] == ROLE
    assert metrics["outlook"]["reason"] == "No relevant ads observed."
    json.dumps(metrics, allow_nan=False)


def test_employer_legal_suffixes_merge():
    state = sample(3, 1)
    for key, name in zip(("0", "1", "2"), ("Oracle", "Oracle Corporation", "ORACLE, Inc.")):
        state["postings"][key] = state["postings"][key].model_copy(update={"company": name})
    top = compute_metrics(state)["employers"]["top"]
    assert len(top) == 1 and top[0]["count"] == 3


def test_fragmented_titles_keep_requested_title():
    state = sample(20, 5)
    for i, key in enumerate(state["postings"]):
        state["postings"][key] = state["postings"][key].model_copy(update={"title": f"Engineer {i}"})
    titles = compute_metrics(state)["titles"]
    assert titles["recommended"] == ROLE and "vary widely" in titles["basis"]


def test_no_ads_in_last_30_days_is_low_not_medium():
    from datetime import timedelta
    state = sample(25, 20)
    for key, p in state["postings"].items():
        state["postings"][key] = p.model_copy(update={"created": NOW - timedelta(days=45)})
    out = compute_metrics(state)["outlook"]
    assert (out["label"], out["confidence"], out["n30"]) == ("Competitive", "Low", 0)
