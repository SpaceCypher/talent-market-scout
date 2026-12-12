"""Adzuna search, posting normalization and cross-page identity."""
import math
import random
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html import unescape
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

import httpx
from langchain_core.tools import BaseTool, InjectedToolArg, tool

from .schemas import COUNTRIES, PageResult, Posting


def _text(value):
    if not isinstance(value, str):
        return ""
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", value)).split())


def _positive(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _created(value):
    try:
        date = datetime.fromisoformat(value)
        return date.astimezone(UTC) if date.tzinfo else date.replace(tzinfo=UTC)
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_link(url):
    if not isinstance(url, str) or re.search(r"[\s\\]", url):
        return False
    try:
        parts = urlsplit(url)
        return (
            parts.scheme == "https" and bool(parts.hostname) and parts.username is None
            and parts.port != 0
            and not {"app_id", "app_key"}.intersection(parse_qs(parts.query.lower()))
        )
    except ValueError:
        return False


def normalize_row(raw: dict, attempt: int) -> Posting | None:
    if not isinstance(raw, dict):
        return None
    identifier = raw.get("id")
    if type(identifier) not in (str, int) or not str(identifier).strip():
        return None
    title = _text(raw.get("title"))
    url = raw.get("redirect_url")
    if not title or not _safe_link(url):
        return None

    company = raw.get("company")
    location = raw.get("location")
    if not isinstance(location, dict):
        location = {}
    area = location.get("area")
    low, high = _positive(raw.get("salary_min")), _positive(raw.get("salary_max"))
    market = COUNTRIES.get(str(raw.get("country", "")).lower())
    flag = raw.get("salary_is_predicted")
    predicted = {"1": True, "true": True, "0": False, "false": False}.get(str(flag).lower())
    # Keep Adzuna's link as given: verified live that removing its query breaks it ("Cannot find page"). The link embeds
    # the public app id (utm_source) but never the app key, which _safe_link rejects.
    return Posting(
        id=str(identifier).strip(), source_ref=url, title=title, attempt=attempt,
        company=(_text(company.get("display_name")) or None) if isinstance(company, dict) else None,
        location=_text(location.get("display_name")),
        area=[item for item in area if isinstance(item, str)] if isinstance(area, list) else [],
        created=_created(raw.get("created")), description=_text(raw.get("description")),
        pay_low=low, pay_high=high,
        # ponytail: ASSUMPTION: verify in live probe that salaries are annual and local.
        pay_currency=market[1] if market and (low or high) else None,
        pay_period="year" if low or high else None,
        salary_is_predicted=predicted,
        contract_time=_text(raw.get("contract_time")) or None,
    )


def _page(response, country, tries):
    failure = PageResult(tries=tries, fatal=True, error="Unexpected Adzuna response format.")
    try:
        payload = response.json()
    except ValueError:
        return failure
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return failure
    count = payload.get("count")
    result = PageResult(tries=tries, provider_count=count if type(count) is int else None)
    for raw in payload["results"]:
        row = normalize_row({**raw, "country": country}, 0) if isinstance(raw, dict) else None
        if row is None:
            result.invalid += 1
        else:
            result.rows.append(row)
    if result.invalid and not result.rows:
        result.fatal = True
        result.error = "No recognizable postings in Adzuna response."
    return result


def _retry_delay(header):
    if header:
        try:
            if header.isdecimal():
                return float(header)
            return max(0, parsedate_to_datetime(header).timestamp() - time.time())
        except (ValueError, OverflowError, OSError):
            pass
    return random.uniform(0.2, 0.5)


class AdzunaClient:
    def __init__(self, app_id: str, app_key: str, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep) -> None:
        self._credentials = {"app_id": app_id, "app_key": app_key}
        self._transport = transport
        self._sleep = sleep

    def search(self, country: str, title: str, location: str, window_days: int,
               page: int, per_page: int = 50) -> PageResult:
        url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
        params = dict(self._credentials, what=title, where=location, results_per_page=per_page,
                      max_days_old=window_days, sort_by="date")
        with httpx.Client(transport=self._transport, timeout=httpx.Timeout(10, connect=3)) as client:
            tries = 0
            while True:
                tries += 1
                retry_after = None
                try:
                    response = client.get(url, params=params)
                except (httpx.TimeoutException, httpx.NetworkError):
                    error = "Adzuna connection failed or timed out. Please try again."
                except (httpx.HTTPError, httpx.InvalidURL):
                    return PageResult(tries=tries, fatal=True, error="Adzuna request failed.")
                else:
                    status = response.status_code
                    if response.is_success:
                        return _page(response, country, tries)
                    if status != 429 and not 500 <= status < 600:
                        return PageResult(tries=tries, fatal=True,
                                          error=f"Adzuna rejected the request ({status}). Check setup.")
                    retry_after = response.headers.get("Retry-After")
                    error = f"Adzuna unavailable ({status}). Please wait before retrying."
                if tries == 2:
                    return PageResult(tries=tries, error=error)
                delay = _retry_delay(retry_after)
                if delay > 10:
                    return PageResult(tries=tries, error=error)
                self._sleep(delay)


def dedupe(rows: list[Posting], seen: dict[str, str]) -> tuple[list[Posting], dict[str, str], int]:
    updated = seen.copy()
    unique = []
    for row in rows:
        url = urlsplit(row.source_ref)
        id_key = "id:" + row.id
        url_key = f"url:{url.scheme}://{url.netloc.lower()}{url.path}"
        original = updated.get(id_key) or updated.get(url_key)
        if original is None:
            unique.append(row)
        updated.setdefault(id_key, original or row.id)
        updated.setdefault(url_key, original or row.id)
    return unique, updated, len(rows) - len(unique)


def make_search_tool(client: AdzunaClient, country: str, per_page: int = 50) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def search_jobs(title: str, location: str, window_days: int,
                    page: Annotated[int, InjectedToolArg]) -> tuple[str, PageResult]:
        """Search live job ads for one job title in one location within the last window_days days."""
        result = client.search(country, title, location, window_days, page, per_page)
        return result.error or f"{len(result.rows)} rows, provider count {result.provider_count}", result

    return search_jobs
