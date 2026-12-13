# Talent Market Scout: write-up

## Architecture

The agent is a typed LangGraph `StateGraph` (`ScoutState`, a `TypedDict` with `operator.add` reducers for anything accumulated across nodes) with 14 nodes in a layered codebase:

- **domain:** Pydantic models plus pure services for salary, skills, statistics, confidence, outlook and grounding.
- **infrastructure:** the Adzuna client, the Anthropic gateway, FX rates and SQLite persistence.
- **agent:** nodes, routing, the tool and the prompts.
- **application:** `ScoutService` and the composition root.
- **presentation:** the CLI, the FastAPI/SSE web UI and the Markdown renderer.

Nodes are small classes that receive their dependencies through Protocols, which is what lets the full graph run in tests with a scripted LLM and a fake job board.

The flow is: **intake → clarify ⟲ → plan → (plan review ⟲) → search agent ⟲ tools → collect → (broaden ⟲ ≤2) → prepare → `Send` × N batches → aggregate → write → remember.**

**Model split.** Two model roles are used: a reasoning model (`claude-opus-5-5`) for assessment, planning, tool calling and writing, and a cheaper extraction model (the same model at low effort) for the parallel batch analysis. Each has a fallback model.

**The key design decision: the LLM never produces a number.** Models interpret the request, choose searches, extract per-posting signals (relevance, seniority, skills, salary stated in text) and write prose. Python computes every statistic, each confidence tag and the outlook rating. The writer receives a fact sheet with ids, confidence and posting counts, and must cite fact ids. A grounding check compares every number in the drafted text against the facts and replaces any sentence that fails with the underlying fact.

## Human in the loop

- **Pause 1, clarification.** `assess_request` returns `is_clear` plus 1–3 questions. A conditional edge routes to `ask_clarification`, which calls `interrupt()` with a typed `ClarificationPrompt` (questions, suggested options, round number). The run resumes with `Command(resume=answers)`. Answers can be a dict, a list or free text, and blanks become "(no answer)". There are at most 2 rounds. The final round forces a decision with explicit assumptions, so a vague user can never trap the run in a loop.
- **Pause 2, plan approval (optional).** `review_plan` interrupts with the drafted `SearchPlan`. The user can approve it, edit fields (validated by `PlanEdits`) or ask for a revision in free text, which loops back to `plan_search` with the feedback (at most 2 revisions).
- **Persistence.** A SQLite checkpointer keeps paused threads across process restarts (`scout resume <thread-id>`). A LangGraph `Store` keeps each user's currency and country between runs.
- **Interfaces.** The CLI and the web UI consume the same typed event stream: started, progress, interrupt, completed, error.

## Failure modes and how they are handled

| Failure | Handling |
|---|---|
| Ambiguous or unsupported request | Asks questions. An unsupported market ends in an explanatory brief instead of an empty search. |
| Too few postings (niche role) | Two broadening retries: wider window, full text and 50 km radius, then nationwide over 90 days. Then the run continues with lowered confidence and a "directional" warning. |
| More than 200 postings | Prioritised by relevance and recency up to 400, then `Send` fan-out in batches of 50. A failed batch falls back to title rules, and the rest still count. |
| Inconsistent pay | Predicted salaries excluded. Hourly, daily, weekly and monthly pay annualised; unknown periods inferred by magnitude per market. Other currencies excluded and counted. IQR outlier removal. Disclosure rate reported. |
| Adzuna 429, 5xx, timeouts | Client-side rate limiter, `Retry-After`-aware exponential backoff (4 attempts). A failed call is recorded in the run notes. A 401/403 stops searching immediately. |
| LLM errors, bad JSON, refusals | SDK retries, then re-parsing, then the fallback model (plus a server-side refusal fallback). Then a rule-based fallback for that node. The brief lists every fallback in its warnings. |
| Hallucinated numbers | Grounding check; ungrounded text is replaced and logged. |

155 offline tests (94% line coverage) exercise these paths, including a full LLM outage and an Adzuna auth failure end to end.

## What's next

1. **Supply side.** Add a candidate-supply signal (e.g. LinkedIn Talent Insights, or profile counts) so "Hard to fill" becomes a demand/supply ratio rather than a demand proxy.
2. **Full descriptions.** Fetch the full posting pages, within each site's terms, to raise skill and salary recall beyond Adzuna's snippets.
3. **Trend lines.** Run the same query weekly in a scheduled job and store snapshots, to report momentum (postings up or down, pay drift).
4. **Evaluation set.** Build labelled briefs for 20–30 role/location pairs, and score extraction accuracy and insight usefulness, before tuning prompts and effort levels.
5. **Multi-source and multi-tenant.** Add a second job source behind the `JobSearchGateway` port with cross-source dedupe, plus authentication and per-team preference namespaces for the web app.
