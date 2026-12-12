# Talent Market Scout

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into a short market brief a customer success manager can hand to a client: how many relevant ads are live, what they pay, which skills employers ask for, and a hiring outlook. **Every number traces back to the job ads behind it.**

The model (Gemini) interprets language, asks clarifying questions and chooses searches. Python owns the counting, pay maths, limits and final validation. Before export, the brief re-checks its relevant-ad count, salary median and pay disclosure against its own evidence list and refuses to export if they disagree.

Optional: paste the client's draft job ad to get a "How your ad compares to the market" section (pay position against the market's middle half, title, and which top market skills are not detected in the draft).

## Graph

```mermaid
flowchart TD
    S([START]) --> I[interpret]
    I -->|clear| P[plan]
    I -->|ambiguous| Q[clarify: interrupt]
    Q -->|Command resume| I
    I -->|unresolved after 2 rounds or cancelled| X[explain_stop]
    P --> C[choose: model calls search_jobs]
    C -->|valid call| F[fetch]
    C -->|nothing left / invalid twice| A[aggregate]
    F --> N[normalize + dedupe]
    N --> B[analyse in batches of 10]
    B --> D{decide: enough relevant ads?}
    D -->|next page| F
    D -->|too few, retries left| R[broaden]
    R --> C
    D -->|enough, retries used, or error| A
    A -->|draft ad given| J[compare_jd]
    J --> W
    A -->|no draft| W[compose brief]
    W --> E([END])
    X --> E
```

The two decisions from the brief are conditional edges: `interpret → clarify | plan | explain_stop` and `decide → fetch | broaden | aggregate`. Broadening is capped at two retries: retry 1 searches an equivalent title at 30 days; retry 2 widens to 60 days and continues paging after pages already read (results are newest-first). Place aliases (Bangalore/Bengaluru) are used only to match ads, never as searches, because Adzuna treats them as the same place. Relevance is judged **before** the "enough?" check, so a page of unrelated jobs cannot satisfy the target.

State (`scout/schemas.py::ScoutState`) holds the raw request, the frozen run clock, the validated `HiringRequest`, pending questions and the question/answer history, the search plan, every attempt (arguments, counts, outcome), postings keyed by id, one decision per analysed ad, metrics and the brief. API clients and keys never enter state.

## Human in the loop

`clarify` calls `interrupt()` with 1–3 questions. The UI shows them and resumes the **same thread** with `Command(resume=answers)`; the in-memory checkpointer (`InMemorySaver`) restores the paused state. Nothing with side effects runs before `interrupt()` because LangGraph re-runs that node from the top on resume. Clear requests skip the pause. Two rounds of vague answers end with a concrete example to retry, and no job search is spent.

## Setup

Requires Python 3.11+.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # fill in the values below
python -m pytest -q     # offline, no keys needed
streamlit run app.py    # web UI with the clarification pause and downloads
python cli.py "Data Analyst, Bangalore" --out samples/clear   # same agent from the terminal
```

`cli.py` asks clarifying questions on stdin, or takes them up front with `--answer id=text`, and `--out` writes `brief.json`, `brief.md` and `conversation.md`.

Keys:
- `GOOGLE_API_KEY`: Google AI Studio API key.
- `GEMINI_MODEL`: the model used for every step. Tested: `gemini-3.5-flash-lite` (about 1–5 s per call).
- `GEMINI_FALLBACK_MODEL` (optional): used only when the primary returns 503/504/429 after two retries. Tested: `gemini-3.1-flash-lite`.

Model availability differs by key: on one key the 2.5 models returned 404, and larger Flash models were often overloaded (503) or took 20–40 s per call. Pick models with a quick call before a demo.
- `ADZUNA_APP_ID` / `ADZUNA_APP_KEY`: free developer keys from developer.adzuna.com.

Supported markets: India and the United States (add more in `scout/schemas.py::COUNTRIES` after a live check).

## How to verify any number

Open the "Trace a number" panel, or the `evidence` list in `brief.json`. Each ad carries its source link, decision, date, employer, the original salary fields and whether the provider predicted them, the annualized midpoint used, and the skills credited to it. Each insight lists the evidence ids it counts.

## Method

- **Demand**: unique relevant ads observed in the window, distinct named employers, top three advertisers. The provider's own hit count is shown only as unfiltered context.
- **Pay**: disclosure rate counts only stated (non-predicted) pay. The band is the middle half (Q1–Q3) of disclosed, comparable annual midpoints, shown only with 5+ such ads. Provider-estimated pay is never in the band.
- **Skills**: positive requirements quoted from the ad, merged through a reviewed alias table (Postgres → PostgreSQL), counted once per ad.
- **Confidence**: High needs ≥30 supporting ads and ≥80% coverage, Medium ≥10 and ≥50%, otherwise Low. Fewer than 10 relevant ads → Low.
- **Outlook** (an advertising-demand proxy, not candidate supply): Hard to fill when the 75-ad target was reached with more results unread and ≥15 employers in 30 days; Favourable when an exhausted search found 1–19 ads from ≤5 employers; otherwise Competitive. Incomplete evidence → Competitive, Low, labelled as insufficient.
- **Status**: `failed` (no usable evidence) > `partial` (some evidence plus a failure, unknowns or shortfall) > `no_matches` > `complete`. An outage is never reported as zero demand.

## Samples

`samples/clear` ("Data Analyst, Bangalore": no questions) and `samples/ambiguous` ("Engineer, Texas": two questions, then Austin) are unedited outputs of `cli.py`. Job links are Adzuna's own redirect links; they include the public app id that Adzuna adds to every link (never the app key). Removing the query breaks the link, which was tested.

## Robustness

| Situation | Behavior |
|---|---|
| Vague request or vague answer | Up to two rounds of 1–3 questions, then a stop with an example; no job search is spent |
| Requested currency differs from the source | Asks before searching; if declined, all pay is removed instead of converted |
| Few relevant ads | Up to two broadening retries (equivalent title, then a 60-day window that continues paging), then a `partial` brief that suggests a wider area |
| More than 200 postings | Analysed in batches of 10 and merged by ad id before any statistics |
| Hourly, monthly, predicted or missing salary | Annualized only when the period is known; predicted and one-sided pay never enter the band |
| Adzuna 429/5xx/timeout | One retry (honors Retry-After up to 10 s), then stop without broadening |
| Gemini 503/504/429 | Two retries, then the fallback model; still failing ads are marked unknown and the brief says so |
| Malformed model output | One repair attempt with the specific validation error, then a safe fallback or `unknown` |
| Prompt injection inside an ad or draft | Passed as delimited data. Relevance needs a verbatim quote of 3+ characters (else the ad is marked unknown); skills must appear in the text; a pay quote must state an amount with a money cue ($, ₹, INR, LPA, k, per year…); a draft's extracted pay must appear in its quote |
| Brief fails its own consistency checks | Export is blocked and the run is reported as failed |

## Known limitations

- Adzuna descriptions are about 500-character snippets, often mostly company boilerplate: in the samples only 23% (Bangalore, 14 of 62) and 16% (Austin, 12 of 77) of relevant ads yielded any concrete skill, so skill findings are Low confidence.
- Adzuna's keyword search is loose: for "Data Analyst, Bangalore" about 70% of returned ads were other jobs. The model filters them, which is why relevance is judged before the "enough postings?" check.
- Adzuna salaries are treated as annual in local currency (consistent with every live sample checked). Most US salaries are provider predictions and are excluded; most India ads state no pay, so Indian pay bands are often unavailable.
- City searches include Adzuna's nearby areas in the same state (e.g. Tarrytown and Bee Cave for Austin); the brief lists them.
- Live runs vary: the model picks broadening titles and judges relevance, so the same request can return a different sample size on another run (for "Data Analyst, Bangalore" we saw 33 to 69 relevant ads).
- One role, one place, English only. No geographic widening without the user: thin results suggest a wider search instead.
- Thresholds are heuristics, not calibrated against hiring outcomes.
- State lives in memory: restarting the app loses paused runs.
