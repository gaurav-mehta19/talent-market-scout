# Talent Market Scout

[![CI](https://github.com/gaurav-mehta19/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/gaurav-mehta19/talent-market-scout/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![LangGraph](https://img.shields.io/badge/built%20with-LangGraph-4b4fd1)

A human-in-the-loop agent built with LangGraph. You give it a hiring request such as *"Data Analyst, Bangalore"* and it returns a structured talent-market brief built from live job postings: volume and freshness of demand, who is hiring, pay, the skills employers ask for, and how hard the role will be to fill.

If the request is ambiguous ("Engineer, Texas"), the agent **pauses and asks** up to three targeted questions before searching. It can also pause a second time so you can **approve or edit the search plan**. Every number in the brief is computed in Python from real Adzuna postings. The LLMs interpret the request, plan and run the search, extract signals from posting text, and write the prose, but they never produce a statistic.

**Quick start** (full details in [Setup](#setup)):

```bash
git clone https://github.com/gaurav-mehta19/talent-market-scout.git
cd talent-market-scout
uv sync
cp .env.example .env
uv run scout serve
```

Fill in the three keys in `.env` before running the last command, then open http://127.0.0.1:8000. Or run it from the terminal: `uv run scout run "Engineer, Texas"`.

---

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Setup](#setup)
4. [Running it](#running-it)
5. [The brief](#the-brief)
6. [How the numbers are produced](#how-the-numbers-are-produced)
7. [Edge cases and failure handling](#edge-cases-and-failure-handling)
8. [Testing and quality](#testing-and-quality)
9. [Project layout](#project-layout)
10. [Limitations](#limitations)

Also see [WRITEUP.md](WRITEUP.md) (the one-page write-up), [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) (the demo walkthrough) and [`samples/`](samples/) (sample runs and how to regenerate them).

---

## What it does

| Step | What happens | LangGraph mechanism |
|---|---|---|
| Intake | Loads the user's saved preferences (currency, country) from the long-term store. The model reads the request as role, location, country, seniority, work mode and currency. | `StateGraph`, `Runtime.store` |
| Clarify | If the request is ambiguous, or the market isn't covered, the graph pauses with 1–3 questions and resumes with your answers. There are at most 2 rounds; after that it proceeds and records its assumptions. | `interrupt()` / `Command(resume=...)`, conditional edge |
| Plan | Drafts title variants, location, date window and a target posting count. You can optionally approve, edit or revise the plan (at most 2 revisions). | second `interrupt()`, conditional edge |
| Search | A tool-calling agent runs `search_jobs` (an `@tool` bound to the model) against Adzuna, sees results, and decides whether to search more. Postings are deduplicated. | `bind_tools`, agent ↔ tool loop |
| Broaden | If fewer than 25 postings match the target titles, the search is broadened and retried, at most twice. If the evidence is still thin, the run continues and the brief says so. | conditional edge with a retry counter |
| Analyse | Up to 400 postings go out in batches of 50, analysed in parallel. A smaller model extracts relevance, seniority, work mode, skills and any salary stated in the text. | `Send` fan-out, `operator.add` reducers |
| Aggregate | Python computes demand, pay and skills statistics, a fact sheet with confidence levels, and the hiring outlook. | pure domain services |
| Brief | The model writes the summary and insights, citing fact ids. Numbers are checked against the facts, and any insight with a number not in the data is replaced. | Pydantic structured output |
| Remember | Saves the currency and country for the next run. | `BaseStore` |

**Must-haves and extras covered:** typed `StateGraph`; `interrupt` and `Command(resume)`; a checkpointer (SQLite, so a paused run survives a restart, or in-memory for tests); conditional edges for both decisions; `@tool` bound to the model; Pydantic structured output. Also: a web UI that handles both pauses, a second pause for plan approval, `Send` for parallel batches, retries plus a fallback model, a LangGraph `Store` for long-term preferences, and a Dockerfile with a Render blueprint for deployment.

---

## Architecture

The code follows a layered (clean) architecture. Dependencies point inward only: `presentation → application → agent → domain`, with `infrastructure` implementing the ports the agent needs.

```mermaid
flowchart LR
    subgraph presentation
        CLI[Typer CLI]
        WEB[FastAPI + SSE web UI]
        MD[Markdown renderer]
    end
    subgraph application
        SVC[ScoutService<br/>start / resume / snapshot]
        CTN[Container<br/>dependency wiring]
    end
    subgraph agent
        G[LangGraph StateGraph]
        N[Nodes]
        T[search_jobs tool]
        BC[Brief composer]
    end
    subgraph domain
        M[Pydantic models]
        S[Pure services<br/>salary, skills, stats,<br/>confidence, outlook, grounding]
    end
    subgraph infrastructure
        A[Adzuna client<br/>retries + rate limit]
        L[Anthropic gateway<br/>fallback model]
        FX[Frankfurter FX]
        P[SQLite checkpointer + store]
    end
    CLI --> SVC
    WEB --> SVC
    SVC --> G
    CTN --> G
    G --> N --> S
    N --> T --> A
    N --> L
    N --> FX
    G --> P
    N --> BC --> S
    S --> M
```

| Layer | Responsibility | Depends on |
|---|---|---|
| `domain` | Models (`HiringRequest`, `JobPosting`, `MarketStats`, `MarketBrief`…) and pure, deterministic services. No IO. | nothing |
| `infrastructure` | Adzuna HTTP client and mapper, rate limiter, Anthropic gateway with model fallback, FX rates, persistence. | domain |
| `agent` | Graph state, nodes, routing, tools, prompts, LLM-facing schemas and the brief composer. Each node is a small class with its dependencies injected. | domain, infrastructure ports (Protocols) |
| `application` | `ScoutService` (start, resume, snapshot, typed `RunEvent` stream) and the composition root. | agent |
| `presentation` | CLI, web API and UI, Markdown and JSON output. | application |

### The graph

```mermaid
graph TD;
    __start__([start]) --> load_preferences
    load_preferences --> assess_request
    assess_request -.->|ambiguous| ask_clarification
    ask_clarification -->|"interrupt() / Command(resume)"| assess_request
    assess_request -.->|clear| plan_search
    assess_request -.->|unsupported market| prepare_analysis
    plan_search -.->|approval on| review_plan
    plan_search -.->|approval off| search_agent
    review_plan -.->|"revise (interrupt)"| plan_search
    review_plan -.->|approve / edit| search_agent
    search_agent -.->|tool calls| execute_searches
    execute_searches -.->|more turns| search_agent
    search_agent -.->|done| collect_postings
    execute_searches -.->|turn cap / auth failure| collect_postings
    collect_postings -.->|"too few, retries left"| broaden_search
    broaden_search --> search_agent
    collect_postings -.->|enough or out of retries| prepare_analysis
    prepare_analysis -.->|"Send × N batches"| analyse_batch
    prepare_analysis -.->|no postings| aggregate_market
    analyse_batch --> aggregate_market
    aggregate_market --> write_brief
    write_brief --> remember_preferences
    remember_preferences --> __end__([end])
```

Regenerate it from the code at any time with `uv run scout graph`.

### Design principles

- **LLMs interpret; Python counts.** Percentiles, shares, counts, confidence and the outlook rating are all deterministic and unit-tested. The brief writer only sees a fact sheet (`[fact_id] (confidence, n postings) statement`) and must cite fact ids. A grounding check rejects any drafted sentence whose numbers do not appear in the facts and substitutes the fact itself.
- **Every node degrades rather than crashes.** If a model call fails, the node falls back to a rule: reading the request literally, a default plan, running the planned searches directly, title-only matching, or template prose. The brief records the fallback in its warnings.
- **Ports and adapters.** Nodes depend on `StructuredLLM`, `ToolCallingLLM`, `JobSearchGateway` and `FxRateProvider` Protocols, so the whole graph runs in tests with fakes and no network.
- **Reusable components.** The domain services, the Adzuna client, the LLM gateway, the Markdown renderer and `ScoutService` have no knowledge of each other's internals. The CLI and the web UI share the same service and event stream.

---

## Setup

### 1. Prerequisites

| Tool | Version | Install |
|---|---|---|
| Python | 3.12 or newer | uv installs it for you if it's missing |
| [uv](https://docs.astral.sh/uv/) | 0.11 or newer | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (macOS/Linux) or `brew install uv` |
| Git | any recent version | |

### 2. Clone and install

```bash
git clone https://github.com/gaurav-mehta19/talent-market-scout.git
cd talent-market-scout
uv sync
```

`uv sync` creates `.venv/` and installs the app plus the dev tools (pytest, ruff, mypy) from the locked `uv.lock`.

### 3. Add your API keys

```bash
cp .env.example .env
```

Open `.env` and fill in:

| Variable | Where to get it |
|---|---|
| `ANTHROPIC_API_KEY` | [Claude Console](https://console.anthropic.com/) → API keys |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | [developer.adzuna.com](https://developer.adzuna.com/) → sign up → the free tier's application id and key |

`.env` is git-ignored and never committed.

### 4. Check the installation

```bash
uv run pytest
uv run scout --help
```

The tests need no keys or network. If you start the app with keys missing, the web UI and `GET /api/health` name the missing variables instead of failing silently.

### 5. Optional settings

Optional tuning variables all start with `SCOUT_` (see `.env.example` and `src/talent_scout/config/settings.py`). The defaults:

| Setting | Default | Purpose |
|---|---|---|
| `SCOUT_PRIMARY_MODEL` / `SCOUT_FALLBACK_MODEL` | `claude-opus-5-5` / `claude-sonnet-5-5` | reasoning model, then the fallback used if it fails |
| `SCOUT_REASONING_EFFORT` / `SCOUT_EXTRACTION_EFFORT` | `medium` / `low` | effort for planning and writing vs bulk extraction |
| `SCOUT_SERVER_SIDE_FALLBACKS` | `true` | lets the API route a refused request to another model |
| `SCOUT_MIN_RELEVANT_POSTINGS` | `25` | below this, the search is broadened |
| `SCOUT_MAX_BROADEN_RETRIES` | `2` | broadening retries |
| `SCOUT_MAX_ANALYSED_POSTINGS` / `SCOUT_ANALYSIS_BATCH_SIZE` | `400` / `50` | analysis cap and batch size |
| `SCOUT_ADZUNA_REQUESTS_PER_MINUTE` | `20` | client-side rate limit |
| `SCOUT_PERSISTENCE` | `sqlite` | `sqlite` (`.scout/`) or `memory` |

`.env` is git-ignored; secrets are never logged (HTTP client loggers are held at WARNING, and error messages never include URLs or keys).

---

## Running it

### CLI

```bash
uv run scout run "Data Analyst, Bangalore"
uv run scout run "Engineer, Texas"
uv run scout run "Engineer, Texas" --auto-approve
uv run scout run "Engineer, Texas" --answers samples/engineer-texas/answers.json
uv run scout resume <thread-id>
uv run scout graph
```

By default the CLI pauses for the plan review; `--auto-approve` skips it. Each run writes `brief.json`, `brief.md` and `transcript.json` (every event, question and answer) to `runs/<request>-<thread>/`, or to `--output-dir`. `--user <id>` selects whose preferences are loaded and saved.

A scripted answers file makes runs reproducible:

```json
{
  "clarifications": [["Software Engineer", "Austin"]],
  "plan_reviews": [{"action": "edit", "edits": {"max_days_old": 14}}]
}
```

An answer to a clarification can be a list (matched to the questions in order), an object `{"answers": {"r1q1": "..."}}`, or a single string applied to every question. A plan review can be `"approve"`, free text (a revision request), `{"action": "revise", "feedback": "..."}` or `{"action": "edit", "edits": {...}}`. Editable fields are `primary_title`, `title_variants`, `location`, `search_nationwide`, `max_days_old` and `target_postings`.

### Web UI

```bash
uv run scout serve
```

Open http://127.0.0.1:8000. Progress streams over server-sent events. Questions appear as a form with suggested answers, the plan appears as an editable form, and the finished brief has JSON and Markdown downloads.

| Endpoint | Purpose |
|---|---|
| `POST /api/runs` | start a run (`{request, user_id, require_plan_approval}`); returns an SSE stream |
| `POST /api/runs/{id}/resume` | answer a pause (`{response}`); returns an SSE stream |
| `GET /api/runs/{id}` | snapshot: awaiting input, in progress or completed |
| `GET /api/runs/{id}/brief.md` | the brief as Markdown |
| `GET /api/health` | readiness, including missing configuration |

### Deployment

`Dockerfile` serves the web UI on `$PORT`, with SQLite state in `/data`. `render.yaml` is a Render blueprint with a persistent disk; set the three secrets in the dashboard. `langgraph.json` exposes the graph to LangGraph Studio / Platform (`talent_scout.application.studio:make_graph`).

---

## The brief

`MarketBrief` is a Pydantic model, serialised to `brief.json` and rendered to `brief.md`:

| Section | Contents |
|---|---|
| **Summary** | 2–3 sentences, grounded in the fact sheet |
| **Hiring outlook** | exactly one of *Favourable*, *Competitive* or *Hard to fill*, with a one-line reason, a confidence level and the underlying signals |
| **Key insights** | 4–7 findings, each with a **High/Medium/Low** confidence tag, the number of postings behind it, the reason for its confidence, and evidence posting ids |
| **Recommendations** | the job title to advertise (an observed title), alternative titles, a salary band (with its basis, plus a converted band if you asked for another currency) and lead skills |
| **Market snapshot** | demand (counts, Adzuna total, freshness, top employers and titles, seniority and work-mode mix), compensation (percentiles, disclosure, exclusions), skills (shares) |
| **Run notes** | questions and answers, the approved plan and how it was reviewed, every search, broadening steps, posting counts (fetched, unique, analysed, relevant, with salary), assumptions, warnings, and model token usage |
| **Sources** | the relevant postings with links |

---

## How the numbers are produced

**Relevance.** A posting counts only if the extraction model marks it as the target occupation. If a batch failed, a rule decides instead: a posting matches when all core tokens of a target title appear in its title, ignoring seniority words.

**Demand.** Relevant postings, distinct employers, the top employers and titles, and the shares posted in the last 7, 14 and 30 days. Adzuna's `count` for the primary title in the requested location gives the market total.

**Compensation.** Everything is converted to one currency (the market's) and one period (annual):

- Adzuna's *predicted* salaries (`salary_is_predicted = 1`) are excluded, because they are modelled, not advertised.
- Salaries stated only in the description are extracted by the model and used when there is no advertised salary.
- The midpoint of each range is annualised: hour × 2080, day × 260, week × 52, month × 12. When the period is unknown, it is inferred from the amount using thresholds for each market (e.g. US: ≤ 200 means hourly, ≤ 15,000 monthly, otherwise annual). The brief reports how many periods were inferred.
- Once there are at least 8 values, outliers outside 3 × IQR are removed. The brief reports P25, median, P75, the disclosure rate and every exclusion.
- If you asked for another currency, P25, median and P75 are also converted with ECB reference rates (Frankfurter). If that fails, the brief warns and keeps the local currency.

**Skills.** Each posting counts a skill at most once. Variants are merged through an alias map plus normalisation for case, punctuation and British/American spelling: *Postgres* becomes *PostgreSQL*, and *Data Visualisation* becomes *Data Visualization*. Shares use all relevant postings as the denominator.

**Confidence.**

| Rule | Effect |
|---|---|
| ≥ 30 supporting postings | High |
| 10–29 | Medium |
| < 10 | Low |
| pay spread: IQR / median > 0.75 | one level down (pay facts) |
| fewer than 20% of postings disclose pay | one level down (pay facts) |
| search broadened beyond the requested location | one level down (location-dependent facts) |

**Hiring outlook.** A transparent score from four signals, each between 0 and 1:

- `volume` = log₁₀(Adzuna total) / log₁₀(2000), capped at 1
- `freshness` = share of postings from the last 14 days
- `breadth` = distinct employers / relevant postings × min(1, n / 30)
- `seniority pressure` = share of senior or lead roles among postings that state a seniority

`score = 0.5·volume + 0.25·freshness + 0.25·breadth`. The rating is **Hard to fill** if (score ≥ 0.6 and seniority ≥ 0.5) or (score ≥ 0.75 and seniority ≥ 0.35), **Competitive** if score ≥ 0.45, and **Favourable** otherwise. With no data it falls back to *Competitive* with Low confidence and says so.

**Salary band.** For a *Favourable* outlook the band is the middle 50% (P25–P75). For *Competitive* and *Hard to fill* it is median to P75, because competition rewards paying above the midpoint.

---

## Edge cases and failure handling

| Situation | Behaviour |
|---|---|
| Vague request ("Engineer, Texas") | Pauses with 1–3 questions with suggested answers. After 2 rounds it proceeds and lists its assumptions. |
| Vague or empty answers | Recorded as given (blank becomes "(no answer)"). The next assessment either asks again or proceeds with explicit assumptions. |
| Market not covered by Adzuna | Asks which country. If the answer is still unsupported, stops searching and returns a brief that explains why. |
| Niche role / too few postings | Broadens at most twice: first by doubling the date window, searching full text and using a 50 km radius; then nationwide over 90 days. Continues with a "treat as directional" warning and lowered confidence. |
| More than 200 postings | Prioritises by relevance and recency up to 400, then analyses them in parallel batches of 50 via `Send`. |
| Hourly vs annual pay, missing pay | Annualised and normalised. Estimates are excluded. Disclosure is reported, and low disclosure lowers confidence. |
| Other currencies | Excluded from the stats and counted. The FX conversion is optional and labelled. |
| Adzuna 429 / 5xx / timeouts | Client-side rate limiter (20/min). Up to 4 attempts, honouring `Retry-After` (capped at 30 s) or exponential backoff with jitter. A failed call is recorded and the run continues. |
| Adzuna 401/403 | Fails fast with no retries, stops searching, and the brief explains the credential problem. |
| LLM errors / malformed output / refusals | SDK retries, then re-parse attempts, then the fallback model (plus a server-side refusal fallback on the primary). Then a rule-based fallback for that node, recorded in the warnings. Only an invalid Anthropic API key stops the run, with a clear error event. |
| Model fabricates a number | The grounding check replaces the sentence with the underlying fact and adds a note to the warnings. |
| Process restart mid-pause | The SQLite checkpointer keeps the thread; `scout resume <thread-id>` or the web resume endpoint continues it. |

---

## Testing and quality

```bash
uv run pytest --cov=talent_scout
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy src
```

There are 155 tests and line coverage is about 94%. They need no network or API keys:

- **Domain:** salary annualisation and period inference, skill merging, dedupe, relevance, percentiles and outliers, confidence, outlook thresholds, facts, broadening, grounding.
- **Infrastructure:** the Adzuna client against `httpx.MockTransport` (mapping, query params, 429 with `Retry-After`, 5xx retries, timeouts, auth failure without leaking the key), rate limiter, FX cache and errors, the LLM gateway's fallback, re-parse and refusal paths, SQLite persistence, and the dependency wiring.
- **End-to-end graph** with a scripted LLM and a fake job board:
  - a clear request with 260 postings in 6 parallel batches
  - clarification plus plan revise and edit
  - vague answers
  - two broadening retries
  - a niche role
  - a full LLM outage
  - Adzuna auth failure
  - an unsupported market
  - the per-turn tool-call cap
  - a fabricated number being replaced
  - preferences persisting across runs
  - an FX outage
- **Presentation:** the Markdown renderer, the output writer, the SSE web flow through both pauses, configuration errors, and the CLI with scripted answers.

CI (`.github/workflows/ci.yml`) runs all of the above on every push.

---

## Project layout

```
src/talent_scout/
├── domain/            models/ (request, posting, search, analysis, brief) and services/ (pure logic)
├── infrastructure/    jobs/ (Adzuna), llm/ (Anthropic gateway), fx/, persistence/
├── agent/             graph.py, state.py, routing.py, nodes/, tools.py, prompts.py, schemas.py
├── application/       service.py, events.py, progress.py, container.py, studio.py
├── presentation/      cli/, web/ (FastAPI + static UI), markdown.py, output.py
└── config/            settings.py
tests/                 unit/ (domain, infrastructure, agent, presentation), integration/, fakes.py
samples/               example runs: brief.json, brief.md, transcript.json
```

---

## Limitations

- **Snippets, not full descriptions.** Adzuna returns about 500 characters of each description, so skill shares and salaries stated in the text are lower bounds.
- **Demand-side only.** The outlook measures employer demand. Candidate supply is not observable from job postings, so "Hard to fill" is a demand and seniority proxy, not a supply/demand ratio.
- **Pay disclosure varies by market.** Excluding Adzuna's estimates is the honest choice, but in some markets (e.g. India) it leaves a small sample. The confidence tags reflect this.
- **Period inference is heuristic.** Unusual amounts (very high hourly contractor rates, very low annual pay) can be misclassified. The brief counts how many periods were inferred.
- **Deduplication is heuristic.** Matching on title, company and location will not catch agency reposts under a different company name.
- **Coverage.** 19 Adzuna countries. Other markets are detected and explained rather than searched.
- **Demo scope.** The web UI has no authentication and is single-tenant. User ids only separate saved preferences.
