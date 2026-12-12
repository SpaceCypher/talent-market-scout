from datetime import datetime, timezone

import pytest

from scout.analysis import compute_metrics
from scout.jd import MAX_JD_CHARS, JDExtract, compare_jd, jd_markdown
from scout.schemas import AdEvidence, HiringRequest, Posting

TITLES = {"a": "Data Engineer", "b": "Data   Engineer", "c": "DATA ENGINEER",
          "d": "Developer", "e": "Analyst", "irrelevant": "Developer"}


def market(k=5):
    postings, results = {}, {}
    for i, (key, title) in enumerate(TITLES.items()):
        salary = 80000 + i * 10000 if i < k else None
        postings[key] = Posting(id=key, source_ref=key, title=title, pay_low=salary, pay_high=salary,
                                pay_period="year", pay_currency="USD", salary_is_predicted=False)
        results[key] = AdEvidence(id=key, decision="irrelevant" if key == "irrelevant" else "relevant",
                                  skills=["PostgreSQL", "C++"] if i < 2 else [])
    return compute_metrics({
        "request": HiringRequest(role="Data Engineer", country="us", location="Boston", scope="city",
                                 seniority=None, work_mode=None, currency=None),
        "as_of": datetime.now(timezone.utc), "attempts": [], "truncated": False,
        "postings": postings, "results": results,
    })


def draft(low=90000, high=110000, period="year", currency="USD"):
    return JDExtract(title="  DEVELOPER ", pay_low=low, pay_high=high, currency=currency,
                     period=period, pay_span=f"{currency} {low}-{high} per {period}")


@pytest.mark.parametrize("midpoint,position", [
    (89000, "below"), (90000, "within"), (100000, "within"), (110000, "within"), (111000, "above"),
])
def test_pay(midpoint, position):
    jd = draft(midpoint - 5000, midpoint + 5000)
    metrics = market()
    c = compare_jd(jd.pay_span.lower().replace(" ", "\n  "), jd, metrics, TITLES, "USD")
    pay = c.pay
    assert pay["position"] == position
    assert pay["client_midpoint"] == midpoint
    assert pay["k"] == len(pay["comparable_ids"]) == 5
    salaries = sorted(metrics["per_ad"][i]["annual_midpoint"] for i in pay["comparable_ids"])
    assert [pay["q1"], pay["median"], pay["q3"]] == salaries[1:4]
    markdown = "\n".join(jd_markdown(c))
    assert f"{position} the advertised middle half" in markdown
    assert "competitive" not in markdown.lower()


@pytest.mark.parametrize("jd,k,reason", [
    (draft(currency="EUR"), 5, "currency"), (draft(), 4, "5 comparable"),
    (draft(high=None), 5, "one-sided"), (draft(period=None), 5, "period"),
    (draft(40, 60, "hour"), 5, "full-time"),
])
def test_pay_skipped(jd, k, reason):
    c = compare_jd(jd.pay_span, jd, market(k), TITLES, "USD")
    assert c.pay is None and reason in c.notes[0]
    assert c.title and c.skills


def test_unverified_quote():
    c = compare_jd("USD 50000 per year", draft(), market(), TITLES, "USD")
    assert c.pay is None and "quote" in c.notes[0]


@pytest.mark.parametrize("jd,schedule,expected", [
    (draft(7000, 9000, "month"), "", 96000),
    (draft(40, 60, "hour"), "FULL-TIME", 104000),
    (draft(40, 60, "hour"), "full time", 104000),
])
def test_annualization(jd, schedule, expected):
    c = compare_jd(f"{schedule} {jd.pay_span}", jd, market(), TITLES, "USD")
    assert c.pay["client_midpoint"] == expected


@pytest.mark.parametrize("basis", ["Titles vary widely (only one match)", "Unverified: fallback"])
def test_unverified_title(basis):
    metrics = market()
    metrics["titles"]["basis"] = basis
    c = compare_jd(draft().pay_span, draft(), metrics, TITLES, "USD")
    assert c.title is None and "skipped" in c.notes[0]


def test_title_counts():
    title = compare_jd("Developer", draft(), market(), TITLES, "USD").title
    assert title["n"] == 5
    assert title["client"]["count"] == 1 and title["client"]["ids"] == ["d"]  # matched case-insensitively, shown as written
    assert title["recommended"] == {"title": "Data Engineer", "count": 3, "ids": ["a", "b", "c"]}
    assert "Search terms" in title["caveat"]


def test_full_draft_skills_and_privacy():
    private = "Our secret observatory is painted chartreuse."
    text = f"Developer\n{draft().pay_span}\n{private}".ljust(MAX_JD_CHARS - 14) + "C and Postgres"
    c = compare_jd(text, draft(), market(), TITLES, "USD")
    skills = {row["skill"]: row for row in c.skills}
    assert skills["PostgreSQL"]["detected"]
    assert not skills["C++"]["detected"]
    for row in c.skills:
        assert row["ids"] == ["a", "b"]
        assert row["count"] == len(row["ids"])
        assert row["share"] == row["count"] / row["n"] == 0.4
    assert "not detected in your draft" in "\n".join(jd_markdown(c))
    assert private.lower() not in c.model_dump_json().lower()


@pytest.mark.parametrize("text,jd", [("  ", draft()), ("a" * (MAX_JD_CHARS + 1), draft()), ("C", None)])
def test_skipped_comparison(text, jd):
    c = compare_jd(text, jd, {}, {}, "USD")
    assert c.pay is c.title is c.skills is None
    assert c.notes


def test_markdown_escapes_title():
    jd = draft()
    jd.title = "[dev](url)"
    c = compare_jd(jd.title, jd, market(), TITLES, "USD")
    assert r"\[dev\](url)" in "\n".join(jd_markdown(c))


def test_hallucinated_amounts_with_a_real_quote_are_rejected():
    text = "Compensation: $110,000 - $130,000 per year."
    fake = draft().model_copy(update={"pay_low": 150000, "pay_high": 170000, "pay_span": "$110,000 - $130,000 per year"})
    c = compare_jd(text, fake, market(), TITLES, "USD")
    assert c.pay is None and any("do not appear" in n for n in c.notes)
