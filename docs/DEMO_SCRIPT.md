# Demo walkthrough (2–3 minutes)

**Setup before recording:** `.env` filled in, `uv run scout serve` running, browser open at http://127.0.0.1:8000, and an editor open on `src/talent_scout/agent/graph.py`.

| Time | Show | Say |
|---|---|---|
| 0:00–0:15 | The empty web UI | "Talent Market Scout turns a hiring request into a market brief built from live Adzuna postings. It's a LangGraph agent with two human-in-the-loop pauses." |
| 0:15–0:35 | `uv run scout graph` output, or the README diagram | "Typed state, 14 nodes, conditional edges for both decisions: clarify or proceed, and broaden or analyse. There's a tool-calling search loop, and a `Send` fan-out for batch analysis." |
| 0:35–1:05 | Type **Engineer, Texas**, keep *Review the search plan* ticked, and run | "This is ambiguous. The graph hits `interrupt()` and asks targeted questions with suggested answers." Pick *Software Engineer* and *Austin*. "The answer goes back in as `Command(resume=...)`, and the checkpointer means this pause would even survive a server restart." |
| 1:05–1:25 | The plan review form | "Second pause: the drafted plan, with title variants, location, date window and target. I'll tighten the window to 14 days and approve." Edit *Days back* and click *Approve and search*. |
| 1:25–1:50 | The progress timeline | "The search agent calls the `search_jobs` tool, sees the results, and decides whether to search more. Postings are deduplicated. If fewer than 25 match, it broadens and retries up to twice. Then postings are analysed in parallel batches of 50." |
| 1:50–2:30 | The brief | "The outlook is exactly one of Favourable, Competitive or Hard to fill, with a one-line reason. Every insight carries a confidence tag and the number of postings behind it. Pay is annualised into one currency, and Adzuna's *predicted* salaries are excluded. Skills are counted once per posting, with variants like Postgres and PostgreSQL merged. The run notes list the questions asked, every search and all assumptions." Click *Download JSON* / *Download Markdown*. |
| 2:30–2:50 | `WRITEUP.md` or `brief_composer.py` | "The key design choice: the LLM never produces a number. Python computes the statistics, and a grounding check replaces any drafted sentence whose numbers aren't in the data. Failures degrade gracefully, and 155 offline tests cover them, including a full LLM outage." |
| 2:50–3:00 | `samples/` folder | "Both required samples are in the repo with their questions and answers. Thanks!" |

**Backup if the network is slow:** walk through `samples/engineer-texas/brief.md` and `transcript.json` instead of running live.
