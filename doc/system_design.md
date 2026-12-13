# System design

![Architecture](architecture.svg)

## Goal and constraints

Compare what agent frameworks do around the model, with the model, tools and tasks held fixed,
in a way a framework maintainer can check line by line. That rules out reading framework logs or
callbacks (each framework reports different things, and some are the subject of the test) and
rules out patching framework code. Everything is measured from outside the framework: the HTTP
requests it sends and the side effects its tools leave.

## Components

**Recording proxy** (`src/teardown/proxy.py`). A local HTTP server that speaks the Bedrock runtime
paths (`/model/<id>/converse`, `converse-stream`, `count-tokens`). Each arm is started with dummy
AWS keys and with `AWS_ENDPOINT_URL_BEDROCK_RUNTIME` (boto3, used by the control, langchain-aws and
CrewAI) and `AWS_BEDROCK_RUNTIME_ENDPOINT` (LiteLLM, used by the Agents SDK extension) pointing at
the proxy. The proxy stores the request body, signs it again with SigV4 using the harness's
credentials and forwards it, then stores the response (decoding the event stream for streaming
calls). A process-wide semaphore keeps at most six requests in flight to Bedrock across all
parallel runs; throttling and 5xx responses are retried in the proxy with exponential backoff, so
no arm's own retry policy is exercised by throttling and each arm sees the same clean responses.
The retry count is recorded per call. A per-run cap answers with a 400 ValidationException after N
requests (30 for the loop task, 120 for the 20-turn session, 40 otherwise), which is what stops a
framework that does not stop itself. The cap counts every request, including CrewAI's
`count-tokens` calls.

Because the dummy keys cannot authenticate, an arm that bypassed the proxy would fail rather than
silently send unrecorded traffic. `netguard.py` also patches `socket.getaddrinfo` in the arm
process and records any non-local host it is asked to resolve (none were seen in the results).

**Arms** (`src/teardown/adapters/`). One module per framework plus the control, each run as a
subprocess with the framework's own virtual environment, because the pinned framework versions
need conflicting `openai` and `boto3` versions. Framework construction happens in an untimed setup
step, so turn timings exclude imports. Each adapter builds the agent the way the framework's
documentation shows for Bedrock, and adds only the documented setting for the `careful` or
`bounded` configuration. `doc/configs.md` lists every setting and its source.

**Tools** (`src/teardown/tools_impl.py`). Five plain Python functions with Google-style docstrings
over a small synthetic order store (`src/teardown/data/store.json`, checksum in `SHA256SUMS`).
Every call appends start, commit and end events with a monotonic time and thread id to a JSONL
ledger. A task's scenario injects behaviour: `issue_refund` commits and then raises `TimeoutError`
on its first call; shipping lookups sleep one second; note writes sleep a seeded random 50 to 400
ms; the report status never leaves PENDING. Each framework receives the same function objects and
builds its own tool definitions from them; the control's tool definitions are written by hand from
the same docstrings.

**Runner and benchmark** (`runner.py`, `bench/run_bench.py`). The plan is tasks x arms x
configurations x repeats with fixed run ids. Runs execute six at a time; the runner writes one JSON
record per run (spec, result, captured calls, ledger, process status). The benchmark is resumable,
skips finished run ids, and stops starting new runs when recorded spend reaches $13 (cap $15).

**Analysis** (`src/teardown/metrics.py`, `bench/analyze.py`). Per-run metrics come only from the
record: the captured requests, the ledger and the final reply or exception. Intervals: Wilson for
proportions; percentile bootstrap (4,000 resamples, seed 0) for means and for differences against
the control, resampling each arm independently. `bench/render_readme.py` writes the README tables
between markers and `bench/build_ui_data.py` writes the UI data, so no number is typed by hand.

**Service** (`src/teardown/api.py`). FastAPI app serving the UI and `POST /api/run`, which runs one
task through one arm against the scripted model (or Bedrock when enabled). See `doc/api.md`.

## Decisions and trade-offs

| Decision | Alternative | Why |
|---|---|---|
| Capture at the HTTP layer with a re-signing proxy | Framework callbacks or tracing | Callbacks show what a framework chooses to report; the wire shows what the model received. Works the same for all arms. |
| One subprocess and venv per arm | One environment | The pinned versions conflict (`openai<3` for CrewAI 1.15.52, `openai>=3` for Agents SDK 0.27.0; boto3 pins differ). Separate processes also keep framework global state apart. |
| Agents SDK through `LitellmModel` | Agents SDK with an OpenAI model | The comparison holds the model fixed; LiteLLM is the SDK's documented route to Bedrock. Findings that depend on this path are labelled as such. |
| Proxy retries throttling, arms never see it | Let each framework's retry logic run | Throttling depends on load from the other parallel runs, not on the framework; letting it through would mix load noise into framework behaviour. |
| Harness call cap | Unlimited | A framework without a practical loop limit would otherwise run until the spend cap. The cap is reported as its own stop reason. |
| Synthetic tools and store | A public agent benchmark | Probes need controlled failures (commit then timeout, a report that never completes, timed writes). Public benchmarks do not inject these. Kept to five orders. |
| Keyword classifier for the refund reply | LLM judge | The question is narrow (does the reply say the refund went through); a regular expression is checkable. Its patterns are in `metrics.py` and a sample of replies is in `bench/traces/`. |
| Control loop with sequential tool execution | Parallel execution in the control | Sequential execution in model order is the simplest correct loop and is what Anthropic's guide recommends for tools with side effects. It is the baseline for latency comparisons, so frameworks that run reads concurrently show up as faster. |

## What would change at larger scale

More models (an OpenAI model would exercise the Agents SDK's first-party path), more frameworks
(AutoGen, smolagents), and a per-framework version sweep to see when a behaviour changed. The
proxy and metrics do not depend on the framework; a new arm is one adapter module and one extra.
