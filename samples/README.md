# Sample runs

Each folder is for one real run against the live Adzuna and Anthropic APIs. `answers.json` holds the scripted answers; running the commands below writes the other three files next to it:

| File | Contents |
|---|---|
| `brief.json` | the structured `MarketBrief` |
| `brief.md` | the same brief rendered as Markdown |
| `transcript.json` | every event of the run, including each pause (questions or plan) and the answer given |
| `answers.json` | the scripted answers used for the run |

| Sample | Request | What it shows |
|---|---|---|
| [`data-analyst-bangalore/`](data-analyst-bangalore/) | `Data Analyst, Bangalore` | a clear request: no questions, plan approved, high-volume analysis |
| [`engineer-texas/`](engineer-texas/) | `Engineer, Texas` | an ambiguous request: the agent pauses to clarify the engineering discipline and the city before planning |

Regenerate them with:

```bash
uv run scout run "Data Analyst, Bangalore" --user sample-bangalore --answers samples/data-analyst-bangalore/answers.json --output-dir samples/data-analyst-bangalore
uv run scout run "Engineer, Texas" --user sample-texas --answers samples/engineer-texas/answers.json --output-dir samples/engineer-texas
```

The clarification answer in `engineer-texas/answers.json` is a single free-text reply, which the agent applies to every question it asks. A person typing at the prompt would answer the same way.
