import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import ToolMessage

from scout.jobs import AdzunaClient, dedupe, make_search_tool, normalize_row
from scout.schemas import PageResult


DATA = json.loads((Path(__file__).parent / "fixtures/adzuna_search.json").read_text())
ARGS = {"title": "Data Analyst", "location": "Austin", "window_days": 30, "page": 1}


def search(*responses):
    requests, sleeps = [], []
    replies = iter(responses)

    def handle(request):
        requests.append(request)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    client = AdzunaClient("test-id", "test-secret", httpx.MockTransport(handle), sleeps.append)
    result = client.search("us", **ARGS, per_page=2)
    assert len(requests) == result.tries == len(responses)
    return result, requests[0], sleeps


def test_search():
    result, request, sleeps = search(httpx.Response(200, json=DATA))
    assert request.method == "GET"
    assert str(request.url).split("?")[0] == "https://api.adzuna.com/v1/api/jobs/us/search/1"
    assert dict(request.url.params) == {
        "app_id": "test-id", "app_key": "test-secret", "what": "Data Analyst",
        "where": "Austin", "sort_by": "date", "max_days_old": "30", "results_per_page": "2",
    }
    assert request.extensions["timeout"]["connect"] == 3
    assert request.extensions["timeout"]["read"] == 10
    assert not sleeps and result.error is None and result.provider_count == 12
    first, second = result.rows
    assert (first.id, first.title, first.company) == ("101", "Data Analyst", "Oak & Elm")
    assert first.description == "Build & maintain reports."
    assert first.location == "Austin, TX" and first.area == ["US", "Texas", "Austin"]
    assert first.created == datetime(2026, 6, 1, 15, 30, tzinfo=UTC)
    assert first.contract_time == "full_time"
    assert (first.pay_low, first.pay_high, first.pay_currency, first.pay_period) == (60000, 85000, "USD", "year")
    assert first.salary_is_predicted is True and second.salary_is_predicted is False
    assert second.pay_low is second.pay_high is second.pay_period is second.pay_currency is None


def test_short_retry_after():
    result, _, sleeps = search(httpx.Response(429, headers={"Retry-After": "1"}),
                               httpx.Response(200, json=DATA))
    assert sleeps == [1] and result.error is None and len(result.rows) == 2


def test_long_retry_after():
    result, _, sleeps = search(httpx.Response(429, headers={"Retry-After": "60"}))
    assert not sleeps and not result.fatal and "wait" in result.error.lower()


@pytest.mark.parametrize("response", [
    httpx.Response(401, text="http://example?app_key=test-secret"),
    httpx.Response(400), httpx.Response(403), httpx.Response(404),
    httpx.Response(200, text="not JSON"), httpx.Response(200, json={"count": 0}),
    httpx.Response(200, json={"results": {}}),
])
def test_fatal(response):
    result, _, sleeps = search(response)
    assert result.fatal and result.error and not sleeps
    assert all(word not in result.error for word in ("test-id", "test-secret", "app_key", "http"))


@pytest.mark.parametrize("failure", [
    httpx.ReadTimeout("http://example?app_key=test-secret"),
    httpx.ConnectError("test-secret"), httpx.Response(503),
])
def test_transient_failure(failure):
    result, _, sleeps = search(failure, failure)
    assert len(sleeps) == 1 and 0 < sleeps[0] < 1
    assert not result.fatal and not result.rows and result.error and "test-secret" not in result.error


@pytest.mark.parametrize(("flag", "expected"), [
    (True, True), (False, False), (1, True), (0, False),
    ("true", True), ("false", False), ("unknown", None), (2, None),
])
def test_prediction_flag(flag, expected):
    raw = dict(DATA["results"][0], salary_is_predicted=flag)
    assert normalize_row(raw, 1).salary_is_predicted is expected


def test_malformed():
    bad = {"title": "Analyst", "redirect_url": "https://jobs.example/1"}
    assert normalize_row(bad, 1) is None
    assert normalize_row(dict(bad, id="1", redirect_url="http://jobs.example/1"), 1) is None
    result, _, _ = search(httpx.Response(200, json={"results": [bad, DATA["results"][0]]}))
    assert result.invalid == len(result.rows) == 1 and not result.fatal
    result, _, _ = search(httpx.Response(200, json={"results": [bad]}))
    assert result.fatal and result.invalid == 1


def test_dedupe():
    row = normalize_row(DATA["results"][0], 3)
    same_id = row.model_copy(update={"source_ref": "https://jobs.example/other"})
    same_url = row.model_copy(update={"id": "103", "source_ref": "https://jobs.example/101#apply"})
    seen = {}
    kept, updated, duplicates = dedupe([row, same_id, same_url], seen)
    assert kept == [row] and row.attempt == 3 and duplicates == 2
    assert seen == {} and updated["url:https://jobs.example/101"] == updated["id:101"] == "101"
    assert dedupe([same_url], updated)[0] == []


def test_search_tool():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=DATA))
    tool = make_search_tool(AdzunaClient("id", "key", transport), "in")
    assert tool.name == "search_jobs"
    assert set(tool.tool_call_schema.model_json_schema()["properties"]) == {"title", "location", "window_days"}
    message = tool.invoke({"name": "search_jobs", "args": ARGS, "id": "c1", "type": "tool_call"})
    assert isinstance(message, ToolMessage) and isinstance(message.artifact, PageResult)
    assert message.content == "2 rows, provider count 12"
    assert message.artifact.rows[0].pay_currency == "INR"


def test_links_keep_adzuna_query_but_never_a_key():
    from scout.jobs import normalize_row
    url = "https://www.adzuna.in/land/ad/9?se=x&utm_medium=api&utm_source=127fa7c7&v=AB"
    assert normalize_row({"id": "9", "title": "Data Analyst", "redirect_url": url}, 0).source_ref == url
    assert normalize_row({"id": "9", "title": "Data Analyst", "redirect_url": url + "&app_key=s"}, 0) is None
