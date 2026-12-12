"""Typed contracts shared by every node: graph state, model outputs, provider rows, public brief."""
from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, ConfigDict, Field

# Tested country -> (Adzuna code, display name, local currency, attribution URL).
# Add a market only after a live probe confirms it.
COUNTRIES: dict[str, tuple[str, str, str]] = {
    "in": ("India", "INR", "https://www.adzuna.in"),
    "us": ("United States", "USD", "https://www.adzuna.com"),
}

# Reviewed spellings of the same place. Model-proposed aliases are never trusted (could name another city).
PLACE_ALIASES: list[set[str]] = [
    {"bangalore", "bengaluru"}, {"bombay", "mumbai"}, {"madras", "chennai"}, {"calcutta", "kolkata"},
    {"gurgaon", "gurugram"}, {"delhi", "new delhi"}, {"new york", "new york city", "nyc"},
    {"poona", "pune"}, {"trivandrum", "thiruvananthapuram"}, {"mysore", "mysuru"},
]

Status = Literal["running", "needs_input", "complete", "partial", "no_matches", "failed", "cancelled"]


def collect(current: Optional[list], update: Optional[list]) -> list:
    """Reducer for parallel Send branches: each batch appends its output; None resets after merging."""
    return [] if update is None else (current or []) + update


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- intake ----------

class HiringRequest(Strict):
    role: str = Field(description="Specific occupation, e.g. 'Software Engineer', never a bare 'Engineer'")
    country: str = Field(description="Adzuna country code, e.g. 'in' or 'us'")
    location: str = Field(description="Search location as the user means it: a city, or a state/region for statewide")
    scope: Literal["city", "state", "country"]
    seniority: Optional[str] = Field(description="Only if the user stated it, else null")
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = Field(description="Only if stated, else null")
    currency: Optional[str] = Field(description="ISO code only if the user asked for one, else null")


class Question(Strict):
    id: str = Field(description="Short stable id like 'discipline' or 'scope'")
    text: str
    field: str = Field(description="HiringRequest field this question resolves")


class IntakeDecision(Strict):
    status: Literal["clear", "needs_input", "cancel"]
    request: Optional[HiringRequest] = Field(description="Filled when status is clear, else null")
    questions: list[Question] = Field(description="1-3 blocking questions when needs_input, else empty")
    assumptions: list[str] = Field(description="Defaults applied, e.g. 'all seniorities'")


class Exchange(Strict):
    questions: list[Question]
    answers: dict[str, str]


# ---------- search ----------

class PlanProposal(Strict):
    """Model output: title variants only. Places are code-owned."""
    titles: list[str] = Field(description="Primary title first, then up to two equivalent variants", min_length=1, max_length=3)
    rationale: str = Field(description="One short sentence on why these variants are equivalent")


class SearchPlan(Strict):
    titles: list[str]
    locations: list[str]
    rationale: str


class SearchArgs(Strict):
    title: str
    location: str
    window_days: int


class Attempt(Strict):
    round: int
    title: str
    location: str
    window_days: int
    page: int
    at: datetime
    tries: int
    returned: int
    provider_count: Optional[int] = None
    outcome: Literal["ok", "empty", "transient_error", "fatal_error"]
    error: Optional[str] = None
    invalid: int = 0
    duplicates: int = 0
    out_of_scope: int = 0
    new_unique: int = 0


class Posting(Strict):
    id: str
    source_ref: str
    title: str
    company: Optional[str] = None
    location: str = ""
    area: list[str] = []
    created: Optional[datetime] = None
    description: str = ""
    pay_low: Optional[float] = None
    pay_high: Optional[float] = None
    pay_currency: Optional[str] = None
    pay_period: Optional[Literal["year", "month", "hour"]] = None
    salary_is_predicted: Optional[bool] = None
    contract_time: Optional[str] = None
    attempt: int = 0


class PageResult(Strict):
    rows: list[Posting] = []
    provider_count: Optional[int] = None
    invalid: int = 0
    tries: int = 1
    error: Optional[str] = None
    fatal: bool = False


# ---------- analysis ----------

class AdJudgement(Strict):
    id: str
    decision: Literal["relevant", "irrelevant", "unknown"]
    fit_span: Optional[str] = Field(description="Short exact quote from title/description supporting the decision, else null")
    skills: list[str] = Field(description="Up to 8 skills explicitly required or preferred, as written in the ad", max_length=8)
    pay_span: Optional[str] = Field(description="Exact quote stating pay, else null. Never infer.")


class BatchResult(Strict):
    ads: list[AdJudgement]


class AdEvidence(Strict):
    id: str
    decision: Literal["relevant", "irrelevant", "unknown", "duplicate", "out_of_scope"]
    reason: Optional[str] = None
    skills: list[str] = []  # canonical, deduplicated
    pay_span: Optional[str] = None


# ---------- graph state ----------

class ScoutState(TypedDict, total=False):
    raw_request: str
    as_of: datetime
    request: Optional[HiringRequest]
    questions: list[Question]
    exchanges: list[Exchange]
    clarify_rounds: int
    status: Status
    plan: Optional[SearchPlan]
    round_index: int
    window: int
    query: Optional[SearchArgs]
    call_id: Optional[str]
    page_no: int
    next_step: str
    truncated: bool
    model_calls: int
    suppress_pay: bool
    target_reached: bool
    requested_currency: Optional[str]  # code-owned once asked, so a re-interpretation cannot drift
    review_plan: bool               # second pause: let the user approve or edit the search plan
    target: int                     # relevant ads to aim for (user-editable at plan review)
    batch_out: Annotated[list, collect]  # per-batch analysis results from parallel Send branches
    jd_text: Optional[str]          # client's draft ad; input only, never exported or logged
    jd_comparison: Optional[dict]
    attempts: list[Attempt]
    page: Optional[PageResult]
    pending: list[Posting]
    seen: dict[str, str]
    postings: dict[str, Posting]
    results: dict[str, AdEvidence]
    notes: Annotated[list[str], operator.add]
    stop_reason: Optional[str]
    metrics: Optional[dict]
    brief: Optional[dict]
