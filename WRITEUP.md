# Talent Market Scout: write-up

A LangGraph agent that turns a hiring request ("Engineer, Texas") into a short market brief a customer success manager can hand to a client. Gemini handles language: understanding the request, asking questions, choosing searches and judging ads. Python handles every number. Demo: [video](https://youtu.be/pd4siGDJeck) · [live app](https://talent-market-scout-sanidhya.streamlit.app/).

## 1. Architecture

```mermaid
flowchart TD
    S([START]) --> I[interpret]
    I -->|request clear?<br/>no| Q[clarify<br/>interrupt #1]
    Q -->|Command resume| I
    I -->|unresolved x2 / cancel| X[explain_stop] --> E1([END])
    I -->|yes| P[plan]
    P -->|review on| V[approve_plan<br/>interrupt #2]
    V -->|cancel| E2([END])
    V -->|approve / edit| C
    P -->|review off| C[choose<br/>model calls @tool search_jobs]
    C -->|valid call| F[fetch: Adzuna] --> N[normalize + dedupe]
    C -->|nothing left / invalid twice| A
    N -->|Send x N batches| B[analyse batch of 10<br/>in parallel]
    B --> M[merge by ad id]
    M --> D{decide<br/>enough relevant ads?}
    D -->|next page| F
    D -->|too few, retries left| R[broaden] --> C
    D -->|enough, retries used, or error| A[aggregate]
    A -->|draft ad given| J[compare_jd] --> W
    A --> W[compose brief] --> E([END])
```

**Why this shape:**
- **Decisions live in conditional edges.** `interpret` routes to clarify, plan or stop. `decide` writes `next_step`, and the edge reads it. Nodes only return partial updates.
- **Relevance is judged before "enough?".** Live, about 70% of Adzuna's "Data Analyst, Bangalore" results were other jobs. Counting raw hits would have stopped the search on noise.
- **Broadening is bounded:** retry 1 tries an equivalent title at 30 days, and retry 2 a 60-day window that continues paging, because results come newest first. A hard cap of 6 pages, 60 model calls and 2 retries means the loop always ends.
- **Parallel analysis with `Send`:** each page's new ads fan out in batches of 10, and a reducer collects them for `merge`. Results join by ad id, never by averaging batch statistics. A run took 18–41 s, down from 60–140 s.

**State, and which node owns each field** (`ScoutState`, a TypedDict of Pydantic records):

| Field group | Owner | Purpose |
|---|---|---|
| `raw_request`, `as_of` | entry | Original text and a frozen clock for every date calculation |
| `request`, `questions`, `exchanges`, `clarify_rounds` | interpret / clarify | A validated `HiringRequest` and the full question-and-answer history |
| `plan`, `target`, `review_plan` | plan / approve_plan | Title variants, place, target (user-editable) |
| `query`, `page_no`, `round_index`, `window`, `attempts` | choose / fetch / decide / broaden | Each search the model chose, with counts and outcome |
| `postings`, `seen`, `results`, `batch_out` | normalize / analyse / merge | One record per ad: decision, quote, skills, pay |
| `metrics`, `brief`, `status`, `stop_reason` | aggregate / compose | Computed numbers and the validated `MarketBrief` |

API clients and keys never enter state. They're injected into `build_graph`, so the checkpointer only ever stores data.

## 2. Human in the loop

```mermaid
sequenceDiagram
    participant U as CSM (UI / CLI)
    participant G as Graph (thread T)
    participant CP as InMemorySaver
    U->>G: invoke("Engineer, Texas")
    G->>G: interpret → ambiguous
    G->>CP: checkpoint at clarify
    G-->>U: interrupt {questions: discipline, scope}
    U->>G: Command(resume={...}) on thread T
    CP-->>G: restore, re-run clarify from the top
    G->>G: interpret → Software Engineer, Austin
    G-->>U: interrupt #2 {plan: titles, target}
    U->>G: Command(resume={action: approve})
    G->>G: choose → fetch → analyse … → compose
    G-->>U: MarketBrief (JSON + Markdown)
```

- **Pause 1, `clarify`:** 1–3 questions, only about things that change the search (for example discipline, or statewide vs. one city). Optional details are never asked about. Two unresolved rounds stop with an example and **zero** searches.
- **Pause 2, `approve_plan`:** approve, edit the titles (up to 3) and the target (10–150), or cancel.
- **Replay safety:** both nodes do nothing before `interrupt()`, because LangGraph re-runs the node on resume. Answers are filtered to the question ids that were asked, and stale or duplicate form submits are rejected.
- **Currency:** a currency the source can't provide triggers its own question. If you decline, pay is removed instead of converted.
- **Long-term memory:** a LangGraph `Store` keyed by user remembers the currency you asked for and your answer, so the next run doesn't ask again.

## 3. Every number traces to real ads

```mermaid
flowchart LR
    AD[Adzuna ad<br/>id, title, snippet,<br/>salary, predicted flag] --> J[Gemini judgement<br/>relevant + verbatim quote,<br/>skills, pay quote]
    J -->|Python checks quote is in the ad,<br/>pay has an amount, skill appears| EV[evidence row]
    EV --> MET[metrics: counts,<br/>median, Q1–Q3, shares]
    MET --> BR[MarketBrief<br/>re-checks n, median, band,<br/>disclosure vs evidence]
    BR --> OUT[brief.json + brief.md<br/>+ Trace-a-number panel]
```

- **Pay band:** the middle half (Q1–Q3) of disclosed, comparable annual salary midpoints, given only when 5 or more ads qualify. Provider-predicted pay is never in the band.
- **Confidence:** High needs at least 30 ads and 80% coverage; Medium needs at least 10 ads and 50%; anything less is Low. Any market-wide claim from a truncated search is capped at Medium.
- **Outlook:** a proxy based on job-ad demand, so it says nothing about candidate supply. Hard to fill needs the target reached with at least 15 employers. Favourable needs a fully read search of 1–19 ads from at most 5 employers. Everything else is Competitive.

## 4. Failure modes (what it gets wrong)

| Observed | Impact | Handling |
|---|---|---|
| Snippets are about 500 characters | Only 18–27% of relevant ads yield a skill | Skill confidence is Low; skills must repeat to be recommended |
| India rarely states pay; US pay is mostly predicted | Bangalore: 3 of 37 state pay, so no band | Null band with the reason given; nothing is estimated |
| Broadening first re-read the same ads | Retries found 0 new ads | Aliases used only for matching; wider windows continue paging |
| Gemini returned 503s and took 20–40 s per call | Runs died or crawled | Retries, then a fallback model; unanalysed ads are marked unknown |
| Same request, different runs | 33 to 69 relevant ads | The plan, every search and every count are disclosed in run notes |
| The outlook is a heuristic | An early version called 25 ads "Hard to fill" | Hard to fill now also requires the target to be reached; thresholds are still uncalibrated |

## 5. What's next

A licensed source with full job descriptions (to fix skills), outlook thresholds calibrated against real time-to-fill, and a Postgres-backed checkpointer and `Store` so pauses and preferences survive restarts.
