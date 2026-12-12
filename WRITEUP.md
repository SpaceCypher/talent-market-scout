# Talent Market Scout: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed `ScoutState`. Nodes return partial updates, and routing lives in conditional edges: `interpret → clarify | plan | explain_stop` ("request clear?") and `decide → fetch | broaden | aggregate` ("enough postings?"). Gemini handles language: it reads the request, asks questions, proposes equivalent titles, chooses each search through a bound `@tool search_jobs`, and judges each ad with a quote from it. Python owns the numbers: limits, dedupe, quartiles, confidence, outlook and the Pydantic `MarketBrief`. Each page's new ads fan out with `Send` into parallel batches of 10 and merge by ad id, which cut a run from about 60–140 s to 35 s. A LangGraph `Store` remembers each user's currency preference across runs. The brief re-checks its headline numbers against its own evidence list before it can be exported.

Relevance is judged **before** the "enough?" check. Live, about 70% of Adzuna's "Data Analyst, Bangalore" results were other jobs, so counting raw hits would have stopped the search on noise.

## Human in the loop

When the request isn't specific, `clarify` calls `interrupt()` with 1–3 questions. The UI or CLI resumes the **same thread** with `Command(resume=answers)`, and `InMemorySaver` restores the state. The node does nothing before `interrupt()` because LangGraph replays it on resume. Answers go into `exchanges` and `interpret` re-runs. Two unresolved rounds end with an example and zero searches. An unsupported currency gets its own question instead of a silent conversion. A second pause, `approve_plan`, shows the search plan before any fetch; the user approves, edits the titles and target, or cancels.

## Failure modes

- **Skills are thin.** Adzuna returns ~500-character snippets, so only 18–27% of relevant ads in the samples yield a concrete skill. Skill findings are Low confidence.
- **Pay depends on the market.** In Austin, most salaries are provider predictions, which are excluded. In Bangalore, 3 of 37 ads stated pay, so there's no band.
- **Broadening first found nothing new.** Newest-first results meant a 60-day window re-read the same pages, and "Bengaluru" returned the same ads as "Bangalore". Fixed: aliases only match, and wider windows continue paging.
- **The outlook is a heuristic** about advertising, not candidate supply. An early version called 25 ads "Hard to fill". The thresholds are uncalibrated.
- **Models were unreliable.** Larger Gemini models returned 503s or took 20–40 s per call. The agent retries, falls back to a second model, and marks unanalysed ads unknown.
- **Runs vary:** 33 to 69 relevant ads for the same request.

## What's next

A licensed source with full job descriptions, calibrated outlook thresholds, and a Postgres-backed checkpointer and store so pauses and preferences survive restarts.
