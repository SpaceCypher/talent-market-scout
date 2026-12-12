"""Deterministic sample statistics and evidence for the brief."""
from collections import Counter, defaultdict
from datetime import timedelta
from difflib import SequenceMatcher
from math import ceil, isfinite
import re

from .schemas import COUNTRIES, Posting
from .skills import canonical, norm


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    left = int(index)
    return ordered[left] + (ordered[ceil(index)] - ordered[left]) * (index - left)


def confidence(support: int, coverage: float | None, n: int, caps: list[str]) -> dict:
    label = "Low"
    if n >= 10 and coverage is not None:
        if support >= 30 and coverage >= 0.80 and not caps:
            label = "High"
        elif support >= 10 and coverage >= 0.50:
            label = "Medium"
    detail = "unknown coverage" if coverage is None else f"{coverage:.0%} coverage"
    reasons = [f"{support} ads, {detail}"]
    if n < 10:
        reasons.append("fewer than 10 relevant ads")
    return {"label": label, "support_n": support, "coverage": coverage,
            "reason": "; ".join(reasons + caps)}


def _share(count, total):
    return count / total if total else None


def _annual_pay(ad: Posting, currency: str):
    low, high = ad.pay_low, ad.pay_high
    if low is None and high is None:
        return None, None, "no salary"
    if ad.salary_is_predicted is not False:
        return None, None, "predicted"
    if ad.pay_currency != currency:
        return None, None, "currency"
    if low is None or high is None:
        return None, None, "one-sided"
    if low > high:
        return None, None, "inverted"
    if low <= 0 or high <= 0:
        return None, None, "nonpositive"

    factor, conversion = 1, None
    if ad.pay_period == "month":
        factor, conversion = 12, "monthly x12"
    elif ad.pay_period == "hour":
        if ad.contract_time != "full_time":
            return None, None, "part-time or unknown hours hourly"
        factor, conversion = 2080, "hourly x40x52"
    elif ad.pay_period != "year":
        return None, None, "unknown period"
    midpoint = (low + high) / 2 * factor
    if not isfinite(midpoint):
        return None, None, "nonfinite"
    return midpoint, conversion, None


def _compensation(ads, results, currency, caps):
    n = len(ads)
    per_ad = {}
    excluded = Counter()
    disclosed_ids, comparable_ids, midpoints = [], [], []
    predicted_only = conversions = 0
    for key, ad in ads.items():
        midpoint, conversion, exclusion = _annual_pay(ad, currency)
        has_salary = ad.pay_low is not None or ad.pay_high is not None
        disclosed = bool(results[key].pay_span) or (has_salary and ad.salary_is_predicted is False)
        per_ad[key] = {"disclosed": disclosed, "annual_midpoint": midpoint,
                       "conversion": conversion, "pay_exclusion": exclusion}
        if disclosed:
            disclosed_ids.append(key)
        elif has_salary:
            predicted_only += 1
        if exclusion:
            excluded[exclusion] += 1
        else:
            comparable_ids.append(key)
            midpoints.append(midpoint)
            conversions += int(conversion is not None)

    k = len(midpoints)
    q1 = percentile(midpoints, 0.25) if k >= 5 else None
    q3 = percentile(midpoints, 0.75) if k >= 5 else None
    return {
        "checked": n, "disclosed": len(disclosed_ids), "disclosed_ids": disclosed_ids,
        "disclosure_rate": _share(len(disclosed_ids), n),
        "comparable": k, "comparable_ids": comparable_ids,
        "median": percentile(midpoints, 0.5) if k else None, "q1": q1, "q3": q3,
        "band": [q1, q3] if k >= 5 else None, "currency": currency, "period": "year",
        "conversions": conversions, "predicted_only": predicted_only, "excluded": dict(excluded),
        "confidence": confidence(k, _share(k, n), n, caps),
    }, per_ad


LEGAL_SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|llp|plc|pvt|private|gmbh)\b")


def _employer(name):
    key = norm(LEGAL_SUFFIX.sub(" ", norm(re.sub(r"[^\w\s]|_", " ", name or ""))))
    return "" if key == "unknown" else key


def _rank(entries, field, limit, role=None):
    """Group (normalized key, spelling, ad ID) triples, counting each ad once."""
    groups = defaultdict(dict)
    for key, spelling, ad_id in entries:
        if key:
            groups[key].setdefault(ad_id, spelling.strip())

    def order(key):
        similarity = SequenceMatcher(None, key, norm(role)).ratio() if role else 0
        return -len(groups[key]), -similarity, key

    top = []
    for key in sorted(groups, key=order)[:limit]:
        group = groups[key]
        display = Counter(group.values()).most_common(1)[0][0]
        top.append({field: display, "count": len(group), "ids": sorted(group)})
    return top


def _outlook(n, dated_named, employers, ids, failed, truncated, target_reached):
    n30 = len(ids)
    e30 = len({employers[i] for i in ids if employers[i]})
    label, level = "Competitive", "Low"
    if not n:
        reason = "No relevant ads observed."
    elif failed or dated_named / n < 0.80:
        cause = "retrieval interrupted" if failed else "fewer than 80% of ads have a date and named employer"
        reason = f"Insufficient evidence for a directional call: {cause}."
    elif n30 == 0:
        reason = "No relevant ads in the last 30 days; only older ads were found."
    elif truncated and target_reached and e30 >= 15:
        label, level = "Hard to fill", "Medium"
        reason = (f"{n30} relevant ads identified across {e30} employers in 30 days; "
                  "additional results were not assessed.")
    elif not truncated and 1 <= n30 <= 19 and e30 <= 5:
        label = "Favourable"
        reason = (f"Only {e30} employers advertised this role here in 30 days "
                  "(limited advertising competition; candidate supply is not measured).")
    else:
        level = "Low" if n30 < 20 and truncated else "Medium"
        status = "search truncated" if truncated else "search exhausted"
        reason = f"{n30} relevant ads across {e30} employers in 30 days; {status}."
    return {"label": label, "reason": reason, "confidence": level,
            "evidence_ids": ids, "n30": n30, "e30": e30}


def _title_choice(titles: list[dict], n: int, role: str) -> dict:
    """Most common exact title, unless titles are too fragmented for that to mean anything (<10% of relevant ads)."""
    if not titles:
        return {"top": titles, "recommended": role, "basis": "Unverified: no relevant ads observed"}
    top = titles[0]
    if top["count"] >= max(2, 0.10 * n):
        return {"top": titles, "recommended": top["title"], "basis": f"Used by {top['count']} of {n} relevant ads"}
    return {"top": titles, "recommended": role,
            "basis": f"Titles vary widely (most common exact title, '{top['title']}', is used by only {top['count']} of {n} ads); "
                     f"keeping the requested title"}


def compute_metrics(state: dict) -> dict:
    request, now = state["request"], state["as_of"]
    results, postings, attempts = state["results"], state["postings"], state["attempts"]
    ads = {i: postings[i] for i in sorted(results) if results[i].decision == "relevant" and i in postings}
    n = len(ads)
    counts = Counter(r.decision for r in results.values())
    assessed = counts["relevant"] + counts["irrelevant"] + counts["unknown"]
    failed = any(a.outcome in ("fatal_error", "transient_error") for a in attempts)
    truncated = state["truncated"]
    caps = ["retrieval interrupted"] if failed else []

    dates = {i: a.created for i, a in ads.items() if a.created and a.created <= now}
    recent = sum(date >= now - timedelta(days=7) for date in dates.values())
    ids30 = [i for i, date in dates.items() if date >= now - timedelta(days=30)]
    employers = {i: _employer(a.company) for i, a in ads.items()}
    named = sum(bool(name) for name in employers.values())
    dated_named = sum(bool(employers[i]) for i in dates)
    employer_top = _rank(((employers[i], a.company, i) for i, a in ads.items()), "name", 3)

    compensation, per_ad = _compensation(ads, results, COUNTRIES[request.country][1], caps)
    described = sum(bool(a.description.strip()) for a in ads.values())
    with_skills = sum(bool(results[i].skills) for i in ads)  # coverage: snippets that actually yielded skills
    entries = ((norm(s), s, i) for i in ads for s in map(canonical, results[i].skills))
    skill_top = _rank(entries, "skill", 5)
    skill_confidence = {}
    for item in skill_top:
        item["share"] = item["count"] / n
        skill_confidence[item["skill"]] = confidence(
            item["count"], with_skills / n, n, caps + ["truncated snippets"])

    titles = _rank(((norm(a.title), a.title, i) for i, a in ads.items()), "title", 3, request.role)
    return {
        "n": n, "relevant_ids": list(ads),
        "accounting": {
            "raw": sum(a.returned for a in attempts), "invalid": sum(a.invalid for a in attempts),
            "duplicates": sum(a.duplicates for a in attempts),
            "out_of_scope": sum(a.out_of_scope for a in attempts),
            "irrelevant": counts["irrelevant"], "unknown": counts["unknown"],
            "relevant": n, "assessed": assessed,
        },
        "retrieval": {
            "failed": failed, "truncated": truncated, "exhausted": not failed and not truncated,
            "window_days": max((a.window_days for a in attempts if a.page > 0), default=0),  # page 0 = failed tool choice, no data
            "provider_counts": [{"title": a.title, "location": a.location, "window_days": a.window_days,
                                 "count": a.provider_count} for a in attempts
                                if a.page == 1 and a.provider_count is not None],
        },
        "demand": {
            "n": n, "dated": len(dates), "recent_7d": recent,
            "recent_share": _share(recent, len(dates)), "unknown_dates": n - len(dates),
            "confidence": confidence(n, _share(assessed - counts["unknown"], assessed), n, caps),
        },
        "employers": {"distinct": len(set(employers.values()) - {""}), "named": named,
                      "top": employer_top, "confidence": confidence(named, _share(named, n), n, caps)},
        "compensation": compensation,
        "skills": {"described": described, "with_skills": with_skills, "top": skill_top, "confidence_by_skill": skill_confidence,
                   "caveat": "Adzuna descriptions are truncated snippets; absence of a skill is not evidence it is unneeded."},
        "titles": _title_choice(titles, n, request.role),
        "outlook": _outlook(n, dated_named, employers, ids30, failed, truncated, state.get("target_reached", False)),
        "per_ad": per_ad,
    }
