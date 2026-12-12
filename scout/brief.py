"""Public brief: built deterministically from validated metrics, validated by Pydantic, rendered to Markdown."""
from __future__ import annotations

import re
from datetime import timedelta
from statistics import median
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .analysis import confidence
from .schemas import COUNTRIES

SCHEMA_VERSION = "1.0"
Conf = Literal["High", "Medium", "Low"]


class Insight(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    dimension: Literal["demand", "recency", "employers", "pay_disclosure", "pay_band", "skill"]
    statement: str
    confidence: Conf
    confidence_reason: str
    support_n: int
    denominator_n: Optional[int]
    evidence_ids: list[str]
    caveat: Optional[str] = None

    @model_validator(mode="after")
    def _support_matches_evidence(self) -> "Insight":
        if self.support_n != len(set(self.evidence_ids)):
            raise ValueError(f"{self.id}: support_n {self.support_n} != {len(set(self.evidence_ids))} evidence ids")
        return self


class Recommendations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    title_basis: str
    salary_band: Optional[str]
    salary_reason: str
    lead_skills: list[str]
    supporting_insight_ids: list[str]
    next_search: Optional[str]


class Outlook(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str
    confidence: Literal["Medium", "Low"]
    evidence_ids: list[str]


class QA(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    answer: str


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    round: int
    title: str
    location: str
    window_days: int
    page: int
    returned: int
    new_unique: int
    provider_count: Optional[int]
    outcome: str


class RunNotes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    questions_and_answers: list[QA]
    assumptions: list[str]
    queries: list[Query]
    target: int
    accounting: dict[str, int]
    stop_reason: Optional[str]
    warnings: list[str]
    model_id: str
    model_calls: int


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    source_ref: str
    attempt: int
    decision: str
    has_description: bool
    exclusion_reason: Optional[str]
    created_utc: Optional[str]
    employer: Optional[str]
    title: str
    pay_low: Optional[float]
    pay_high: Optional[float]
    pay_currency: Optional[str]
    pay_period: Optional[str]
    salary_is_predicted: Optional[bool]
    disclosed: bool
    annual_midpoint: Optional[float]
    conversion: Optional[str]
    pay_exclusion: Optional[str]
    skills: list[str]


class MarketBrief(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = SCHEMA_VERSION
    status: Literal["complete", "partial", "no_matches", "failed"]
    role: str
    location: str
    as_of_utc: str
    source: str
    window_days: int
    summary_sentences: list[str] = Field(min_length=2, max_length=3)
    insights: list[Insight]
    recommendations: Recommendations
    outlook: Outlook
    run_notes: RunNotes
    metrics: dict
    evidence: list[Evidence]
    jd_comparison: Optional[dict] = None

    @model_validator(mode="after")
    def _references_resolve(self) -> "MarketBrief":
        relevant = {e.id for e in self.evidence if e.decision == "relevant"}
        for ins in self.insights:
            if not set(ins.evidence_ids) <= relevant:
                raise ValueError(f"{ins.id} cites ads that are not relevant evidence")
        if not set(self.outlook.evidence_ids) <= relevant:
            raise ValueError("outlook cites ads that are not relevant evidence")
        jd = self.jd_comparison or {}
        jd_ids = set((jd.get("pay") or {}).get("comparable_ids", [])) | {i for s in jd.get("skills") or [] for i in s["ids"]}
        if not jd_ids <= relevant:
            raise ValueError("JD comparison cites ads that are not relevant evidence")
        ids = {i.id for i in self.insights}
        if not set(self.recommendations.supporting_insight_ids) <= ids:
            raise ValueError("recommendation references an unknown insight")
        # Recompute headline numbers from the exported evidence so the JSON cannot disagree with itself.
        if self.metrics.get("n", len(relevant)) != len(relevant):
            raise ValueError("relevant count does not match evidence")
        pay = self.metrics.get("compensation") or {}
        if pay.get("q1") is not None and not pay["q1"] <= pay["median"] <= pay["q3"]:
            raise ValueError("quartiles out of order")
        if pay.get("median") is not None:
            from .analysis import percentile
            mids = [e.annual_midpoint for e in self.evidence if e.id in set(pay["comparable_ids"])]
            if None in mids or len(mids) != pay["comparable"] or abs(median(mids) - pay["median"]) > 0.5:
                raise ValueError("salary median does not match exported evidence")
            band = [percentile(mids, 0.25), percentile(mids, 0.75)] if len(mids) >= 5 else None
            got = pay.get("band")
            if (band is None) != (got is None) or (band and any(abs(a - b) > 0.5 for a, b in zip(band, got))):
                raise ValueError("salary band does not match exported evidence")
            if band and (abs(pay["q1"] - band[0]) > 0.5 or abs(pay["q3"] - band[1]) > 0.5):
                raise ValueError("salary quartiles do not match exported evidence")
        disclosed = {e.id for e in self.evidence if e.disclosed}
        if pay and set(pay.get("disclosed_ids", [])) != disclosed:
            raise ValueError("pay disclosure does not match exported evidence")
        return self


def status_for(metrics: dict, attempts: int, target: int) -> str:
    """Precedence: failed > partial > no_matches > complete. Never present incomplete evidence as zero demand."""
    acc, n, failed = metrics["accounting"], metrics["n"], metrics["retrieval"]["failed"]
    if attempts == 0 or (n == 0 and (failed or acc["unknown"] > 0)) or (acc["assessed"] and acc["unknown"] == acc["assessed"]):
        return "failed"
    if n == 0:
        return "no_matches"
    if failed or acc["unknown"] > 0 or n < target:
        return "partial"
    return "complete"


def money(v: Optional[float], cur: str) -> str:
    return "n/a" if v is None else f"{cur} {v:,.0f}"


def pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def wider_area(state: dict, metrics: dict) -> Optional[str]:
    req = state["request"]
    if req.scope == "country":
        return None
    if req.scope == "state":
        return f"{req.role} across {COUNTRIES[req.country][0]}"
    for pid in metrics["relevant_ids"] or list(state["postings"]):
        area = state["postings"][pid].area
        if len(area) >= 2:  # Adzuna area: [country, state/region, ...]
            return f"{req.role}, {area[1]} statewide"
    return f"{req.role} in the wider region around {req.location}"


def build_brief(state: dict, metrics: dict, model_id: str = "unknown", target: int = 75) -> MarketBrief:
    req = state["request"]
    cur = COUNTRIES[req.country][1]
    n = metrics["n"]
    dem, emp, pay, sk, ttl, out = (metrics[k] for k in ("demand", "employers", "compensation", "skills", "titles", "outlook"))
    window = metrics["retrieval"]["window_days"] or 30
    status = status_for(metrics, len(state["attempts"]), target)
    ids = metrics["relevant_ids"]
    show_pay = not state.get("suppress_pay")

    insights: list[Insight] = []

    def add(iid: str, dim: str, statement: str, conf: dict, evidence: list[str], denom: Optional[int], caveat=None):
        insights.append(Insight(id=iid, dimension=dim, statement=statement, confidence=conf["label"],
                                confidence_reason=conf["reason"], support_n=len(set(evidence)),
                                denominator_n=denom, evidence_ids=sorted(set(evidence)), caveat=caveat))

    add("demand", "demand", f"{n} unique relevant ads observed in the last {window} days.", dem["confidence"], ids, n,
        "Count of ads retrieved and judged relevant, not a census of openings." if metrics["retrieval"]["truncated"] else None)
    if n:
        if dem["dated"]:
            recent_ids = [i for i in ids if (p := state["postings"][i].created) and p >= state["as_of"] - timedelta(days=7)]
            add("recency", "recency", f"{dem['recent_7d']} of {dem['dated']} dated ads ({pct(dem['recent_share'])}) were posted "
                f"in the last 7 days.", confidence(dem["dated"], dem["dated"] / n, n, ["newest-first retrieval"]),
                recent_ids, dem["dated"], "Ads are fetched newest first, so this overstates recency in large markets.")
        top = emp["top"]
        lead = ", ".join(f"{e['name']} ({e['count']})" for e in top) or "no named employers"
        add("employers", "employers", f"{emp['distinct']} distinct employers; top advertisers: {lead}.", emp["confidence"],
            [i for e in top for i in e["ids"]], n, "Agencies may advertise for several clients.")
        if show_pay:
            add("pay_disclosure", "pay_disclosure", f"{pay['disclosed']} of {n} ads ({pct(pay['disclosure_rate'])}) state pay.",
            confidence(n, 1.0, n, ["retrieval interrupted"] if metrics["retrieval"]["failed"] else []), pay["disclosed_ids"], n,
            f"{pay['predicted_only']} ads had only provider-estimated pay, not counted." if pay["predicted_only"] else None)
        if show_pay and pay["median"] is not None:
            band = f"middle half {money(pay['q1'], cur)}–{money(pay['q3'], cur)}, " if pay["band"] else ""
            add("pay_band", "pay_band", f"Advertised annual pay: {band}median {money(pay['median'], cur)} "
                f"(from {pay['comparable']} ad{'s' if pay['comparable'] != 1 else ''} with comparable salaries).", pay["confidence"], pay["comparable_ids"], n,
                None if pay["band"] else "Fewer than 5 comparable salaries, so no band.")
        for i, s in enumerate(sk["top"][:3]):
            add(f"skill_{i+1}", "skill", f"{s['skill']} is requested in {s['count']} of {n} ads ({pct(s['share'])}).",
                sk["confidence_by_skill"][s["skill"]], s["ids"], n, sk["caveat"])

    # Summary: 2-3 sentences rendered from typed values only.
    if n:
        top1 = emp["top"][0]["name"] if emp["top"] else None
        s1 = (f"We found {n} relevant {req.role} ads in {req.location} over the last {window} days from "
              f"{emp['distinct']} employers" + (f", led by {top1}." if top1 else "."))
        if not show_pay:
            s2 = "Pay is not reported because the requested currency differs from the source and no currency conversion is done."
        elif pay["band"]:
            s2 = (f"{pay['disclosed']} of {n} ads disclose pay; the middle half of advertised salaries is "
                  f"{money(pay['q1'], cur)}–{money(pay['q3'], cur)} a year (median {money(pay['median'], cur)}).")
        elif pay["median"] is not None:
            k = pay["comparable"]
            s2 = f"Only {k} ad{'s give' if k != 1 else ' gives'} a comparable salary (median {money(pay['median'], cur)}), too few for a band."
        else:
            s2 = (f"{pay['disclosed']} of {n} ads state pay, but none give a comparable annual range, so no salary band is given."
                  if pay["disclosed"] else f"None of the {n} ads state pay, so no salary band is given.")
        summary = [s1, s2]
        if sk["top"]:
            s = sk["top"][0]
            summary.append(f"{s['skill']} is the most requested skill ({s['count']} ads, {pct(s['share'])}).")
    else:
        summary = [f"No relevant {req.role} ads were observed in {req.location} over the last {window} days.",
                   "This reflects the searches listed in the run notes, not a confirmed absence of demand."]

    lead_skills = [s["skill"] for s in sk["top"] if s["count"] >= max(3, round(0.1 * n))][:3]
    recs = Recommendations(
        title=ttl["recommended"], title_basis=ttl["basis"],
        salary_band=f"{money(pay['q1'], cur)}–{money(pay['q3'], cur)} per year" if show_pay and n and pay["band"] else None,
        salary_reason=("Pay suppressed: requested currency differs from the source and no FX conversion is done."
                       if not show_pay else
                       "Middle half of disclosed, comparable advertised salaries; provider estimates excluded."
                       if n and pay["band"] else "Not enough disclosed, comparable salaries for an evidence-backed band."),
        lead_skills=lead_skills,
        supporting_insight_ids=[i.id for i in insights if i.dimension in ("pay_band", "skill")],
        next_search=wider_area(state, metrics) if status in ("partial", "no_matches") else None,
    )

    qa = [QA(question=q.text, answer=e.answers.get(q.id) or "(skipped)") for e in state["exchanges"] for q in e.questions]
    queries = [Query(round=a.round, title=a.title, location=a.location, window_days=a.window_days, page=a.page,
                     returned=a.returned, new_unique=a.new_unique, provider_count=a.provider_count, outcome=a.outcome)
               for a in state["attempts"]]
    warnings = [x for x in dict.fromkeys(state["notes"]) if x.startswith(("Search plan", "Broadening"))
                or "could not" in x or "unknown" in x]
    assumptions = [x for x in dict.fromkeys(state["notes"]) if x not in warnings]
    if req.scope == "city":
        from .graph import place_names
        wanted = {n.lower() for n in place_names(req.location)}
        near = sorted({state["postings"][i].area[-1] for i in ids if state["postings"][i].area
                       and not wanted & {a.lower() for a in state["postings"][i].area[2:]}} - {""})
        if near:
            assumptions.append(f"Includes ads Adzuna places near {req.location} (same region): {', '.join(near[:8])}"
                               + (" and others." if len(near) > 8 else "."))

    per_ad = metrics["per_ad"]
    evidence = []
    for pid, r in sorted(state["results"].items()):
        p = state["postings"].get(pid)
        if p is None:
            continue
        pa = per_ad.get(pid, {}) if show_pay else {}
        pay_fields = dict(pay_low=p.pay_low, pay_high=p.pay_high, pay_currency=p.pay_currency, pay_period=p.pay_period,
                   salary_is_predicted=p.salary_is_predicted) if show_pay else dict(
                   pay_low=None, pay_high=None, pay_currency=None, pay_period=None, salary_is_predicted=None)
        evidence.append(Evidence(
            id=pid, source_ref=p.source_ref, attempt=p.attempt, decision=r.decision,
            has_description=bool(p.description.strip()),
            exclusion_reason=r.reason if r.decision != "relevant" else None,
            created_utc=p.created.isoformat() if p.created else None, employer=p.company, title=p.title,
            **pay_fields, disclosed=pa.get("disclosed", False),
            annual_midpoint=pa.get("annual_midpoint"), conversion=pa.get("conversion"),
            pay_exclusion=pa.get("pay_exclusion"), skills=r.skills))

    return MarketBrief(
        status=status, role=req.role, location=f"{req.location}, {COUNTRIES[req.country][0]}",
        as_of_utc=state["as_of"].isoformat(), source=COUNTRIES[req.country][2] + " (Adzuna API)",
        window_days=window, summary_sentences=summary, insights=insights, recommendations=recs,
        outlook=Outlook(label=out["label"], reason=out["reason"], confidence=out["confidence"], evidence_ids=out["evidence_ids"]),
        run_notes=RunNotes(questions_and_answers=qa, assumptions=assumptions, queries=queries, target=target,
                           accounting=metrics["accounting"], stop_reason=state.get("stop_reason"), warnings=warnings,
                           model_id=model_id, model_calls=state["model_calls"]),
        metrics={k: v for k, v in metrics.items() if k != "per_ad" and (show_pay or k != "compensation")}, evidence=evidence,
        jd_comparison=state.get("jd_comparison"))


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>|#])")


def esc(text: str) -> str:
    """Escape untrusted provider text so it cannot inject Markdown links, HTML or table breaks."""
    return _MD_SPECIAL.sub(r"\\\1", text.replace("\n", " "))


def to_markdown(b: MarketBrief) -> str:
    L = [f"# Talent market brief: {esc(b.role)}, {esc(b.location)}", "",
         f"*Status: {b.status} · Data as of {b.as_of_utc} · Source: {b.source} · Window: {b.window_days} days*", "",
         "## Summary", "", " ".join(esc(s) for s in b.summary_sentences), "",
         "## Insights", "", "| Finding | Confidence | Ads (n) |", "|---|---|---|"]
    for i in b.insights:
        L.append(f"| {esc(i.statement)}{' — ' + esc(i.caveat) if i.caveat else ''} | {i.confidence} ({esc(i.confidence_reason)}) | "
                 f"{i.support_n}{'/' + str(i.denominator_n) if i.denominator_n is not None else ''} |")
    r = b.recommendations
    L += ["", "## Recommendations", "",
          f"- **Job title:** {esc(r.title)} — {esc(r.title_basis)}",
          f"- **Salary band:** {esc(r.salary_band) if r.salary_band else 'not recommended'} — {esc(r.salary_reason)}",
          f"- **Lead skills:** {', '.join(esc(s) for s in r.lead_skills) or 'none repeated often enough to recommend'}"]
    if r.next_search:
        L.append(f"- **Next search:** {esc(r.next_search)}")
    L += ["", "## Hiring outlook", "", f"**{b.outlook.label}** ({b.outlook.confidence} confidence) — {esc(b.outlook.reason)}",
          "", "*Outlook is a job-advertising demand proxy; candidate supply and time-to-fill are not observed.*", ""]
    if b.jd_comparison:
        from .jd import JDComparison, jd_markdown
        L += jd_markdown(JDComparison.model_validate(b.jd_comparison)) + [""]
    L += ["## Run notes", ""]
    n = b.run_notes
    if n.questions_and_answers:
        L += [f"- **Q:** {esc(q.question)} **A:** {esc(q.answer)}" for q in n.questions_and_answers]
    else:
        L.append("- No clarifying questions were asked.")
    acc = n.accounting
    L += [f"- Postings: {acc.get('raw', 0)} retrieved, {acc.get('duplicates', 0)} duplicates, "
          f"{acc.get('out_of_scope', 0)} out of scope, {acc.get('invalid', 0)} malformed, {acc.get('assessed', 0)} analysed "
          f"({acc.get('relevant', 0)} relevant, {acc.get('irrelevant', 0)} irrelevant, {acc.get('unknown', 0)} unknown). Target {n.target}.",
          f"- Stop reason: {esc(n.stop_reason or 'n/a')}",
          f"- Model: {esc(n.model_id)}, {n.model_calls} calls."]
    L += [f"- Assumption: {esc(a)}" for a in n.assumptions]
    L += [f"- Warning: {esc(w)}" for w in n.warnings]
    L += ["", "| Round | Title | Location | Days | Page | Returned | New | Provider count | Outcome |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {q.round} | {esc(q.title)} | {esc(q.location)} | {q.window_days} | {q.page} | {q.returned} | {q.new_unique} | "
          f"{q.provider_count if q.provider_count is not None else 'n/a'} | {q.outcome} |" for q in n.queries]
    L += ["", "Every figure above is recomputable from the `evidence` list in the companion brief.json "
          "(ids, original pay fields, inclusion decisions). Provider counts are unfiltered context, not demand."]
    return "\n".join(L) + "\n"
