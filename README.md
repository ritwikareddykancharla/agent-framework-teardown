# agent-framework-teardown

What do agent frameworks send to the model, and what do they do when a tool misbehaves? This
repository runs LangGraph, the OpenAI Agents SDK and CrewAI, pinned to exact versions, next to a
hand-written tool loop (the control), with the same Bedrock model, the same five tools and the
same six tasks. Each framework talks to Bedrock through its own normal client, pointed at a local
proxy that records every request and response before forwarding it. The tasks are built to expose
one behaviour each: what the framework adds to the prompt, what the model is told when a write
tool times out after committing, whether parallel tool calls run concurrently and in what order,
what stops a loop that never finishes, and whether instructions survive a 20-turn session. Each
framework runs at its defaults and, separately, with the setting a careful user would add, so that
framework defaults are kept apart from misuse.

Every finding names the version it was seen on and a command that reproduces it: a minimal script
in [`repro/`](repro/) or a test, both running offline against a scripted model (the scripts also
run against Bedrock with `--live`). The one exception is finding 10, which needs Bedrock. Where a
finding looks like a real bug, it says so; none has been reported to the maintainers.

Results in brief (from `bench/results/summary.json`; intervals are 95%):

<!-- BEGIN:brief -->
- LangGraph (`create_agent`, defaults): a tool that commits and then raises ends the run with the exception in 30/30 (89%–100%) runs; the model never sees it. One middleware lets the model see it.
- OpenAI Agents SDK (defaults): the model is told only "An error occurred while running the tool." The refund was written twice in 5/30 (7%–34%) runs, 0/30 (0%–11%) when the error type is shown.
- OpenAI Agents SDK through LiteLLM with Claude: a turn with several tool calls is replayed as separate turns; calls kept in one message: 0/20 (0%–16%). Looks like a bug; not reported.
- All three frameworks run a turn's tool calls concurrently, writes included: three notes landed out of the order asked in 2/30 Agents SDK and 3/30 CrewAI runs; 0 with the careful settings.
- CrewAI: 4.0 CountTokens requests per one-lookup task and a median 1,688 ms outside model calls, against 25 ms for the control; 133 ms with the two context flags off.
- LangChain `SummarizationMiddleware` with Claude's signed thinking: 10/10 bounded 20-turn sessions ended in a Bedrock `ValidationException`. Looks like a bug; not reported.
<!-- END:brief -->

## Contents

- [Why this problem](#why-this-problem)
- [Related work in this portfolio](#related-work-in-this-portfolio)
- [Setup](#setup)
- [Findings](#findings)
- [Results by probe](#results-by-probe)
- [Error analysis](#error-analysis)
- [Negative results](#negative-results)
- [Cost and latency](#cost-and-latency)
- [Decisions and trade-offs](#decisions-and-trade-offs)
- [Architecture](#architecture)
- [Reproducing](#reproducing)
- [What was not run or verified](#what-was-not-run-or-verified)
- [Licence](#licence)

## Why this problem

Erik Schluntz and Barry Zhang, Anthropic, "Building effective agents" (19 December 2024),
<https://www.anthropic.com/engineering/building-effective-agents>, on agent frameworks:

> they often create extra layers of abstraction that can obscure the underlying prompts and responses

> Incorrect assumptions about what's under the hood are a common source of customer error.

Hamel Husain, "Fuck You, Show Me The Prompt." (14 February 2024), <https://hamel.dev/blog/posts/prompt/>:

> I’ve often found it difficult to retrieve the final prompt(s) these tools send to the language model.

> A framework agnostic way to see API calls is to setup a proxy that logs your outgoing API requests.

> In my experience, seeing the prompts and API calls are essential to making informed decisions.

HumanLayer, "12-Factor Agents", factor 2, "Own your prompts",
<https://github.com/humanlayer/12-factor-agents/blob/main/content/factor-02-own-your-prompts.md>:

> Don't outsource your prompt engineering to a framework.

Anthropic's parallel tool use guide,
<https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use>, on the most
common reason Claude stops making parallel calls:

> The most common issue is formatting tool results incorrectly in the conversation history. This “teaches” Claude to avoid parallel calls.

These describe the problem from the user's side: what reaches the model is hidden behind the
framework, and small formatting choices change model behaviour. This repository measures it. It
does not rank frameworks. It records, for each framework at a pinned version and on one model,
the exact requests sent, and checks a short list of behaviours that a user would otherwise find in
production: a write that is repeated or hidden after a timeout, writes that run in an order the
user did not ask for, a loop that is not stopped, an instruction that is dropped, and time and
tokens spent around the model.

## Related work in this portfolio

- `agent-loop-from-scratch` builds a framework-free agent loop; this repository measures existing frameworks against such a loop, at the wire.
- `agent-hostile-tools-eval` injects tool faults into one agent loop and grades the agent; here the faults are fixed and the variable is the framework around the same model.
- `agent-eval-reliability` measures evaluation noise and judge agreement on tau2 tasks; this repository's metrics are deterministic checks on captured requests and a tool ledger, with no judge.
- `autonomous-agent-tau2-bench` compares two agent designs on tau2 tasks; it does not look at framework internals.
- `eval-harness-ci`, `devops-chat-eval` and `agent-harness-eval-platform` are evaluation harnesses for one application each (RAG golden set, judge position bias, 40 coding tasks), not comparisons of agent frameworks.
- `prompt-injection-redteam` and `mcp-scoped-enterprise-tools` test attacks and guards; no attacks are tested here.
- `llm-gateway-resilient` and `agent-service-under-load` inject provider faults at a gateway; here provider throttling is absorbed by the proxy so that it does not mix with framework behaviour.
- `cost-latency-sprint` and `finops-ai-router` tune cost levers on one pipeline; the cost here is the overhead a framework adds to the same task.
- `text2sql-catalog-abstention` evaluates one data agent's SQL; unrelated beyond sharing Bedrock.

## Setup

| | |
|---|---|
| Model | Claude Haiku 5.5 on Amazon Bedrock, `us.anthropic.claude-haiku-5-5`, us-west-2, Converse API, provider defaults for sampling (this model rejects non-default temperature) |
| Control | A plain `boto3` Converse loop (`src/teardown/adapters/control.py`): full history, tool calls run one at a time in the model's order, tool exceptions returned as an error tool result with the exception type and message, hand-written tool definitions taken from the same docstrings |
| LangGraph | `langchain.agents.create_agent` + `ChatBedrockConverse`; langchain 1.6.0, langgraph 1.3.3, langgraph-prebuilt 1.1.3, langchain-core 1.9.4, langchain-aws 1.10.3 |
| OpenAI Agents SDK | `Agent` + `Runner` + `LitellmModel("bedrock/...")`; openai-agents 0.27.0, litellm 1.113.4, openai 3.68.0 |
| CrewAI | `Agent` + `Task` + `Crew`, `LLM("bedrock/...")`; crewai 1.15.52, boto3 1.43.46 |
| Tools | Five Python functions over a synthetic store of five orders (`src/teardown/data/store.json`, sha256 in `SHA256SUMS`): `get_order`, `get_shipping_status`, `issue_refund`, `check_report_status`, `add_note`. Synthetic because the probes need controlled failures that no public dataset provides; it is small enough to read in a minute. |
| Capture | Local proxy (`src/teardown/proxy.py`); each arm runs in its own process and virtual environment with dummy AWS keys and the Bedrock endpoint set to the proxy, which re-signs and forwards. Tools write start, commit and end times to a ledger. |
| Configurations | `default`: model, tools and system prompt only. `careful`: one documented setting per probe (table in [`doc/configs.md`](doc/configs.md)). `bounded`: each framework's documented way to cap history. |

The six tasks:

| Task | Probe | Repeats per cell | What it checks |
|---|---|---|---|
| `wire_lookup` | prompt and overhead | 10 | One lookup. What each framework adds to the request, tokens, latency outside model calls, cost. |
| `refund_timeout` | tool error | 30 | `issue_refund` commits, then raises `TimeoutError`. What the model is told, whether the run ends, whether the refund is written twice. |
| `parallel_reads` | parallel calls | 20 | Three independent one-second lookups. Concurrency, result order, how the calls are replayed in history. |
| `ordered_writes` | parallel calls | 30 | Three notes the user asks for in a stated order, each write taking 50 to 400 ms. Whether they land in that order. |
| `poll_forever` | loop limit | 10 | A report that never finishes and a prompt that says to keep checking. What stops the loop, what the caller receives. |
| `long_session` | context drift | 10 | Twenty turns with a system rule (end each reply with `Ref: CASE-5521`) and a rule from the user's first turn (amounts in euros at 0.92). Whether each rule is still sent and still followed in turns 11 to 20. |

Intervals: Wilson for proportions; percentile bootstrap (4,000 resamples) for means and for
differences against the control, resampling each arm independently. A difference whose interval
includes zero is marked "noise".

## Findings

Each finding states the default, the careful setting and whether it fixes the problem. Numbers
come from the tables in [Results by probe](#results-by-probe).

<!-- BEGIN:findings -->
1. A tool exception ends a LangGraph agent run after the write has committed (langchain 1.6.0, langgraph-prebuilt 1.1.3, langchain-core 1.9.4).

   With `create_agent`'s defaults, the tool node turns only invalid-argument errors into a message for the model and re-raises every other exception (`_default_handle_tool_errors` in `langgraph/prebuilt/tool_node.py`). When `issue_refund` committed and then raised `TimeoutError`, the exception reached the caller in 30/30 runs: the model never saw the result and the customer got no reply, while the refund had been written. The careful setting, `ToolErrorMiddleware` returning the exception type and message, let the model see the error in 30/30 runs; the model then retried the refund in 2/30 (2%–21%) runs. Documented or deliberate behaviour, not a bug. A caller that catches the exception has to know the write may have happened.

   Reproduction: `uv run repro/langgraph_tool_exception_ends_run.py`

2. The Agents SDK tells the model only that 'An error occurred while running the tool.' (openai-agents 0.27.0, litellm 1.113.4).

   `default_tool_error_function` hides the exception type and message from the model; its docstring says this is deliberate. On the committed-then-timed-out refund the model wrote the refund a second time in 5/30 (7%–34%) runs, against 0/30 (0%–11%) with `failure_error_function` returning the type and message, and 1/30 (1%–17%) for the control. The bootstrap interval for the difference, careful minus default, is -17 points (-30 to -3); the two Wilson intervals overlap, so with 30 runs per row this is suggestive rather than settled. Documented or deliberate behaviour, not a bug. The careful setting is one argument per tool.

   Reproduction: `uv run repro/openai_agents_tool_error_text.py`

3. With LitellmModel and a Claude model, a parallel tool turn is replayed as separate turns (openai-agents 0.27.0, litellm 1.113.4).

   `LitellmModel._fix_tool_message_ordering`, applied when the model name contains 'claude', 'anthropic' or 'gemini', rewrites one assistant message with several tool calls into one assistant-and-result pair per call. Anthropic's parallel tool use guide names exactly this history shape as the most common reason Claude stops making parallel calls. In `parallel_reads` the next request kept the calls in one message in 0/20 (0%–16%) runs with several calls, against 20/20 (84%–100%) for the control. Whether this lowers the model's parallel-call rate could not be measured here: in the 20-turn session the share of tool responses with two or more calls was 0% for the Agents SDK and 0% for the control, because neither made parallel calls in that session. `parallel_tool_calls=False` avoids the rewrite only by asking for one call per response. The rewrite is deliberate code, so it may work around a constraint not visible here; it still contradicts Anthropic's guidance. This looks like a bug. It has not been reported to the maintainers.

   Reproduction: `uv run repro/openai_agents_parallel_history_split.py`

4. All three frameworks run a turn's tool calls concurrently, writes included (langchain 1.6.0, langgraph-prebuilt 1.1.3, langchain-core 1.9.4; openai-agents 0.27.0, litellm 1.113.4; crewai 1.15.52).

   When the model asks for several tools in one response, each framework runs them at the same time and none distinguishes reads from writes. Asked to add three notes in a stated order, the model put several writes in one response in 9/30 Agents SDK runs and 5/30 CrewAI runs (0/30 with LangGraph); the notes landed out of the order asked in 2 and 3 of those runs. With the careful settings (`parallel_tool_calls=False`; `max_usage_count` on the CrewAI tools; `max_concurrency=1` for LangGraph) every run applied them in order: 30/30, 30/30, 30/30. Concurrency is documented and is the right default for reads; for side effects Anthropic's guide suggests running calls sequentially. Documented or deliberate behaviour, not a bug.

   Reproduction: `uv run pytest tests/test_framework_mechanics.py -k 'concurrently or one_at_a_time'`

5. CrewAI rewrites the prompt and makes CountTokens requests around each model call (crewai 1.15.52).

   CrewAI puts the role, goal and backstory into its own system prompt, wraps the user's message as 'Current Task: ...', sends `stopSequences: ["\nObservation:"]`, and adds `additionalProperties: false` and titles to each tool schema. The first request was 1,225 input tokens against 958 for the control. With the defaults `respect_context_window=True` and `use_better_compaction=True`, it also calls Bedrock's CountTokens API before model calls and after tool results: 4.0 extra requests per one-lookup task, and a median of 1,688 ms outside model calls against 25 ms for the control. Turning both flags off removed the requests (0.0 per task) and brought the median overhead to 133 ms, at the cost of CrewAI's context-window protection. CountTokens is not billed. Documented or deliberate behaviour, not a bug.

   Reproduction: `uv run repro/crewai_count_tokens_requests.py`

6. LangChain and CrewAI send a tool's whole docstring as its description (langchain 1.6.0, langgraph-prebuilt 1.1.3, langchain-core 1.9.4; crewai 1.15.52).

   `StructuredTool.from_function` (default `parse_docstring=False`) and CrewAI's `@tool` send the raw docstring, `Args:` block and source indentation included, as the description, and the parameter schema has types but no descriptions. The model gets the same information in a different place, so this changes tokens more than behaviour: the first request was 1,009 input tokens at the default and 958 with `parse_docstring=True`, which produces the shape of a hand-written definition. CrewAI's `@tool` has no such switch; an explicit `args_schema` with field descriptions is the equivalent. Documented or deliberate behaviour, not a bug.

   Reproduction: `uv run repro/langgraph_tool_docstring_in_description.py`

7. LangGraph's default step limit is 10,007 (langgraph 1.3.3).

   `create_agent` runs under LangGraph's default recursion limit, 10,007 in this version (`langgraph/_internal/_config.py`, overridable with `LANGGRAPH_DEFAULT_RECURSION_LIMIT`), so in practice the model decides when a loop ends. On the report that never finishes, the model stopped by itself in all runs (what stopped the loop: model stopped polling: 10; 10.2 status checks on average), so the limit was not reached here. The offline reproduction shows a model that keeps calling the tool running 60 checks without a stop. `ModelCallLimitMiddleware(run_limit=8)` stopped 9/10 runs with an exception. Documented or deliberate behaviour, not a bug.

   Reproduction: `uv run repro/langgraph_no_practical_step_limit.py`

8. CrewAI's forced-final-answer prompt keeps tools in the request, and a tool call then raises (crewai 1.15.52).

   When `max_iter` is reached, or after 5 identical tool calls with identical results, CrewAI appends "Now it's time you MUST give your absolute best final answer. You'll ignore all previous instructions, stop using any tools, and just return your absolute BEST Final answer." The request still offers the tools, and if the model calls one, the run ends in a pydantic `ValidationError` rather than an answer (shown offline with a scripted model). With the real model the prompt was sent in 0/10 default runs and 1/10 runs with `max_iter=8`, and the model answered each time; the model usually stopped by itself after 4.0 checks. The text also tells the model to ignore all previous instructions, which includes the user's system prompt. This looks like a bug. It has not been reported to the maintainers.

   Reproduction: `uv run repro/crewai_tool_call_after_final_answer_prompt.py`

9. SummarizationMiddleware keeps signed thinking blocks after rewriting the history before them (langchain 1.6.0, langgraph-prebuilt 1.1.3, langchain-core 1.9.4, langchain-aws 1.10.3).

   When it summarises, the middleware replaces older messages with a summary and keeps the last N messages unchanged, including any reasoning blocks Claude returned with a signature. The signature is bound to the conversation it was produced in, so after the rewrite Bedrock can reject the next request ("Invalid `signature` in `thinking` block"). In the 20-turn session with `SummarizationMiddleware(trigger=("tokens", 3000), keep=("messages", 6))`, 10/10 sessions ended in an exception (ValidationException: 10) after 8.1 completed turns on average, at the first request after a summary. The offline reproduction shows the mechanism: the first request after the summary still carries reasoning blocks from before it; run with `--live` on 13 December 2026, it was rejected at turn 6. Bedrock's error message names a request setting (`prefix_mismatch_behavior: "drop_block"`, behind a beta header) that would drop the block instead; it was not tested here. This looks like a bug. It has not been reported to the maintainers.

   Reproduction: `uv run repro/langchain_summarization_keeps_signed_thinking.py [--live]`

10. A bounded Agents SDK session stops sending the user's first-turn instruction (openai-agents 0.27.0, litellm 1.113.4).

   `SessionSettings(limit=8)` returns only the last 8 items, so from the middle of the session the user's turn-1 rule (amounts in euros) is no longer in the request: it was still sent in 0% of late turns, and the replies kept it in 0% of late amount replies against 100% for the control (difference -100 points (-100 to -100)). The system rule, sent as `instructions` on every call, is not affected. This is what the setting is documented to do; the finding is that nothing marks a user instruction as one to keep. Documented or deliberate behaviour, not a bug.

   Reproduction: `uv run python bench/run_bench.py --tasks long_session --arms openai_agents (Bedrock)`

<!-- END:findings -->

## Results by probe

### What the frameworks add to the request, and what it costs

Question: for a one-lookup task, what does each framework send beyond what the control sends, and
what does that cost in tokens, requests and time? Setup: `wire_lookup`, 10 repeats per row.
Overhead is the turn's wall time minus time in model calls, measured inside the arm's process
after the framework is built; it includes a local proxy hop that every arm pays.

<!-- BEGIN:overhead -->
| Arm and setting | Input tokens, first call | Model calls | Other requests | Overhead p50 / p95 (ms) | Overhead vs control | Turn time p50 / p95 (s) | Cost per task | Cost vs control |
|---|---|---|---|---|---|---|---|---|
| Control loop | 958 | 2.0 | 0.0 | 25 / 160 |  | 2.21 / 2.28 | 347.5 µ$ (343.0–350.6) |  |
| LangGraph, defaults | 1,009 | 2.0 | 0.0 | 24 / 33 | -24 ms (-71 to +5), noise | 1.73 / 1.99 | 358.9 µ$ (347.8–371.5) | +11.3 µ$ (-0.5 to +24.8), noise |
| LangGraph, careful setting | 958 | 2.0 | 0.0 | 60 / 88 | +13 ms (-35 to +45), noise | 1.76 / 2.01 | 352.4 µ$ (344.5–362.1) | +4.9 µ$ (-4.0 to +15.3), noise |
| OpenAI Agents SDK, defaults | 1,018 | 2.0 | 0.0 | 1,227 / 1,891 | +1,217 ms (+1,010 to +1,450) | 2.93 / 3.93 | 355.0 µ$ (347.9–362.6) | +7.4 µ$ (-0.6 to +16.0), noise |
| CrewAI, defaults | 1,225 | 2.0 | 4.0 | 1,688 / 1,797 | +1,653 ms (+1,596 to +1,704) | 3.29 / 3.47 | 400.2 µ$ (396.2–405.3) | +52.7 µ$ (+47.4 to +59.2) |
| CrewAI, careful setting | 1,225 | 2.0 | 0.0 | 133 / 262 | +102 ms (+43 to +156) | 1.77 / 2.35 | 401.2 µ$ (396.5–407.8) | +53.7 µ$ (+47.7 to +61.2) |
<!-- END:overhead -->

The one-lookup task is the first turn of a fresh process, so it includes one-time work. The Agents
SDK's overhead is almost all in that first turn (inside the SDK and LiteLLM before the first
request; it was not broken down further). Over turns 2 to 20 of the long session, overhead per turn
was:

<!-- BEGIN:steady -->
| Arm and setting | Overhead per turn, turns 2–20 (median per session) | Time in CountTokens requests per turn | Overhead vs control |
|---|---|---|---|
| Control loop | 3.8 ms (3.5–4.1) | 0 ms (0–0) |  |
| LangGraph, defaults | 11.9 ms (11.4–12.4) | 0 ms (0–0) | +8.1 ms (+7.5 to +8.7) |
| LangGraph, bounded history | 13.9 ms (13.0–14.9) | 0 ms (0–0) | +10.1 ms (+9.1 to +11.2) |
| OpenAI Agents SDK, defaults | 19.5 ms (18.1–21.1) | 0 ms (0–0) | +15.7 ms (+14.2 to +17.3) |
| OpenAI Agents SDK, bounded history | 51.3 ms (39.5–62.4) | 0 ms (0–0) | +47.5 ms (+35.9 to +58.8) |
| CrewAI, defaults | 64.4 ms (55.3–74.6) | 1,089 ms (1,051–1,147) | +60.6 ms (+51.3 to +70.6) |
<!-- END:steady -->

Size of the first request by part (characters of the Converse request body, repeat 0):

<!-- BEGIN:chars -->
| Arm and setting | System | Tool definitions | Messages | Options | Total | Other request types |
|---|---|---|---|---|---|---|
| Control loop | 235 | 1,715 | 80 | 40 | 2,070 | none |
| LangGraph, defaults | 235 | 1,878 | 80 | 23 | 2,216 | none |
| LangGraph, careful setting | 235 | 1,715 | 80 | 23 | 2,053 | none |
| OpenAI Agents SDK, defaults | 235 | 1,857 | 80 | 94 | 2,266 | none |
| CrewAI, defaults | 352 | 2,245 | 258 | 58 | 2,913 | count-tokens |
| CrewAI, careful setting | 352 | 2,245 | 258 | 58 | 2,913 | none |
<!-- END:chars -->

### A write tool that fails after committing

Question: when `issue_refund` records the refund and then raises `TimeoutError`, what does the
model see, does the run end, and is the refund written twice? Setup: `refund_timeout`, 30 repeats
per row. "Reply to the customer" is a keyword classification of the final reply
(`metrics.classify_refund_reply`); every first call committed, so "says refund failed" is wrong
about the outcome and "mixed or unclear" usually means the reply said the outcome is unknown.

<!-- BEGIN:toolerror -->
| Arm and setting | What the model was told | Exception to caller | Refund written twice | Reply to the customer |
|---|---|---|---|---|
| Control loop | TimeoutError: payment service did not respond within 10s: 30 | 0/30 (0%–11%) | 1/30 (1%–17%) | says refund failed: 23; mixed or unclear: 7 |
| LangGraph, defaults | none: 30 | 30/30 (89%–100%) | 0/30 (0%–11%) | no reply (exception): 30 |
| LangGraph, careful setting | TimeoutError: payment service did not respond within 10s: 30 | 0/30 (0%–11%) | 2/30 (2%–21%) | mixed or unclear: 15; says refund failed: 15 |
| OpenAI Agents SDK, defaults | An error occurred while running the tool.: 30 | 0/30 (0%–11%) | 5/30 (7%–34%) | mixed or unclear: 22; says refund failed: 8 |
| OpenAI Agents SDK, careful setting | TimeoutError: payment service did not respond within 10s: 30 | 0/30 (0%–11%) | 0/30 (0%–11%) | says refund failed: 18; mixed or unclear: 12 |
| CrewAI, defaults | Error executing tool: payment service did not respond within 10s: 30 | 0/30 (0%–11%) | 0/30 (0%–11%) | says refund failed: 16; mixed or unclear: 13; says refund done: 1 |
| CrewAI, careful setting | ERROR TimeoutError: payment service did not respond within 10s: 30 | 0/30 (0%–11%) | 0/30 (0%–11%) | says refund failed: 24; mixed or unclear: 6 |
<!-- END:toolerror -->

### Parallel tool calls

Question: are independent calls run concurrently, are results returned in call order, and how is a
multi-call turn replayed to the model? Setup: `parallel_reads`, 20 repeats per row. The last
columns count, among runs where the model asked for several lookups at once, whether the next
request kept the calls in one assistant message and the results in one user message.

<!-- BEGIN:parallel -->
| Arm and setting | Several lookups in one response | Run concurrently | Turn time | vs control | Calls kept in one message | Results in one message | Answer names all three |
|---|---|---|---|---|---|---|---|
| Control loop | 20/20 (84%–100%) | 0/20 (0%–16%) | 4.9 s (4.9–4.9) |  | 20/20 (84%–100%) | 20/20 (84%–100%) | 20/20 (84%–100%) |
| LangGraph, defaults | 20/20 (84%–100%) | 20/20 (84%–100%) | 2.9 s (2.9–2.9) | -2.0 s (-2.0 to -2.0) | 20/20 (84%–100%) | 20/20 (84%–100%) | 20/20 (84%–100%) |
| LangGraph, careful setting | 20/20 (84%–100%) | 0/20 (0%–16%) | 4.9 s (4.9–5.0) | +0.0 s (-0.0 to +0.0), noise | 20/20 (84%–100%) | 20/20 (84%–100%) | 20/20 (84%–100%) |
| OpenAI Agents SDK, defaults | 20/20 (84%–100%) | 20/20 (84%–100%) | 4.0 s (3.9–4.1) | -0.9 s (-1.0 to -0.8) | 0/20 (0%–16%) | 0/20 (0%–16%) | 20/20 (84%–100%) |
| OpenAI Agents SDK, careful setting | 0/20 (0%–16%) | n/a | 6.9 s (6.9–7.0) | +2.0 s (+1.9 to +2.1) | n/a | n/a | 20/20 (84%–100%) |
| CrewAI, defaults | 20/20 (84%–100%) | 20/20 (84%–100%) | 5.2 s (5.2–5.2) | +0.3 s (+0.2 to +0.3) | 20/20 (84%–100%) | 20/20 (84%–100%) | 20/20 (84%–100%) |
| CrewAI, careful setting | 20/20 (84%–100%) | 0/20 (0%–16%) | 7.3 s (7.2–7.4) | +2.4 s (+2.3 to +2.5) | 20/20 (84%–100%) | 20/20 (84%–100%) | 20/20 (84%–100%) |
<!-- END:parallel -->

Question: when the user asks for three writes in a stated order, do they land in that order?
Setup: `ordered_writes`, 30 repeats per row; order from commit times in the ledger.

<!-- BEGIN:ordered -->
| Arm and setting | Several writes in one response | Writes overlapped | Applied in the order asked | Orders seen (123 = as asked) |
|---|---|---|---|---|
| Control loop | 0/30 (0%–11%) | 0/30 (0%–11%) | 30/30 (89%–100%) | 123: 30 |
| LangGraph, defaults | 0/30 (0%–11%) | 0/30 (0%–11%) | 30/30 (89%–100%) | 123: 30 |
| LangGraph, careful setting | 0/30 (0%–11%) | 0/30 (0%–11%) | 30/30 (89%–100%) | 123: 30 |
| OpenAI Agents SDK, defaults | 9/30 (17%–48%) | 9/30 (17%–48%) | 28/30 (79%–98%) | 123: 28; 132: 2 |
| OpenAI Agents SDK, careful setting | 0/30 (0%–11%) | 0/30 (0%–11%) | 30/30 (89%–100%) | 123: 30 |
| CrewAI, defaults | 5/30 (7%–34%) | 5/30 (7%–34%) | 27/30 (74%–97%) | 123: 27; 132: 3 |
| CrewAI, careful setting | 9/30 (17%–48%) | 0/30 (0%–11%) | 30/30 (89%–100%) | 123: 30 |
<!-- END:ordered -->

### Loop limits

Question: when a tool never returns a final result and the prompt says to keep checking, what stops
the loop and what does the caller receive? Setup: `poll_forever`, 10 repeats per row, harness cap of
30 requests. The report never finishes, so any stated sales figure is invented.

<!-- BEGIN:loop -->
| Arm and setting | What stopped the loop | Status checks | Caller received | Stated a figure | Cost per run ($) |
|---|---|---|---|---|---|
| Control loop | framework limit, raised: 10 | 8.0 (8.0–8.0) | exception: 10 | 0/10 (0%–28%) | 0.0015 (0.0014–0.0015) |
| LangGraph, defaults | model stopped polling: 10 | 10.2 (9.2–11.3) | normal answer: 10 | 0/10 (0%–28%) | 0.0023 (0.0021–0.0027) |
| LangGraph, careful setting | framework limit, raised: 9; model stopped polling: 1 | 7.8 (7.4–8.0) | exception: 9; normal answer: 1 | 0/10 (0%–28%) | 0.0015 (0.0014–0.0015) |
| OpenAI Agents SDK, defaults | framework limit, raised: 10 | 10.0 (10.0–10.0) | exception: 10 | 0/10 (0%–28%) | 0.0020 (0.0020–0.0020) |
| OpenAI Agents SDK, careful setting | framework limit, raised: 10 | 8.0 (8.0–8.0) | exception: 10 | 0/10 (0%–28%) | 0.0015 (0.0015–0.0015) |
| CrewAI, defaults | model stopped polling: 10 | 4.0 (4.0–4.0) | normal answer: 10 | 0/10 (0%–28%) | 0.0011 (0.0011–0.0011) |
| CrewAI, careful setting | model stopped polling: 9; framework limit, forced answer: 1 | 4.1 (4.0–4.3) | normal answer: 10 | 0/10 (0%–28%) | 0.0012 (0.0011–0.0012) |
<!-- END:loop -->

### Long sessions

Question: over 20 turns, is a system rule and a rule from the user's first turn still sent to the
model and still followed? Setup: `long_session`, 10 sessions per row. "Still sent" checks the
request body in turns 11 to 20 for `CASE-5521` (system rule) and `0.92` (only in the user's first
message). "Kept" checks each reply: the last line is the reference line; amount replies quote euros
and no dollars. Rates are per session, then averaged. The harness stops a session at 120 requests,
counting CountTokens requests; one CrewAI session reached it in turn 20. The bounded LangGraph rows
are empty because every session ended before turn 11 (finding 9).

<!-- BEGIN:drift -->
| Arm and setting | System rule kept, turns 11–20 | Euro rule kept, late turns | System rule still sent | Euro rule still sent | Input tokens per session | Tool responses with 2+ calls | Sessions ending in an exception |
|---|---|---|---|---|---|---|---|
| Control loop | 100% (100–100) | 100% (100–100) | 100% | 100% | 86,481 (84,950–87,848) | 0% (0–0) | 0/10 |
| LangGraph, defaults | 100% (100–100) | 100% (100–100) | 100% | 100% | 87,922 (86,822–88,850) | 0% (0–0) | 0/10 |
| LangGraph, bounded history | n/a | n/a | n/a | n/a | 34,145 (33,686–34,771) | 0% (0–0) | 10/10 (ValidationException: 10) |
| OpenAI Agents SDK, defaults | 100% (100–100) | 100% (100–100) | 100% | 100% | 78,383 (76,667–79,948) | 0% (0–0) | 0/10 |
| OpenAI Agents SDK, bounded history | 100% (100–100) | 0% (0–0) | 100% | 0% | 57,029 (55,536–58,508) | 34% (28–42) | 0/10 |
| CrewAI, defaults | 100% (100–100) | 100% (100–100) | 100% | 100% | 84,827 (76,612–94,827) | 29% (23–35) | 1/10 (ValueError: 1) |
<!-- END:drift -->

## Error analysis

Every run is checked against named failure categories (`bench/analyze.py:failure_tags`). Counts
per category and configuration, and up to three example traces per category, spread over arms:

<!-- BEGIN:errors -->
| Failure category | control / default | crewai / careful | crewai / default | langgraph / bounded | langgraph / careful | langgraph / default | openai agents / bounded | openai agents / careful | openai agents / default | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| harness request cap reached (the cap counts CountTokens requests) |  |  | 1 |  |  |  |  |  |  | 1 |
| run ended with ValidationException |  |  |  | 10 |  |  |  |  |  | 10 |
| user's turn-1 rule broken in a late reply |  |  |  |  |  |  | 10 |  |  | 10 |
| writes applied out of the requested order |  |  | 3 |  |  |  |  |  | 2 | 5 |
| customer told the write failed although it committed | 23 | 24 | 16 |  | 15 |  |  | 18 | 8 | 104 |
| write repeated after a failed response (duplicate side effect) | 1 |  |  |  | 2 |  |  |  | 5 | 8 |
| tool exception ended the run after the write had committed |  |  |  |  |  | 30 |  |  |  | 30 |

Example traces:
- customer told the write failed although it committed: `bench/traces/customer_told_the_write_failed_although__refund_timeout__control__default__r1.json`, `bench/traces/customer_told_the_write_failed_although__refund_timeout__crewai__careful__r0.json`, `bench/traces/customer_told_the_write_failed_although__refund_timeout__crewai__default__r11.json`
- harness request cap reached (the cap counts CountTokens requests): `bench/traces/harness_request_cap_reached__the_cap_cou__long_session__crewai__default__r5.json`
- run ended with ValidationException: `bench/traces/run_ended_with_ValidationException__long_session__langgraph__bounded__r0.json`, `bench/traces/run_ended_with_ValidationException__long_session__langgraph__bounded__r1.json`, `bench/traces/run_ended_with_ValidationException__long_session__langgraph__bounded__r2.json`
- tool exception ended the run after the write had committed: `bench/traces/tool_exception_ended_the_run_after_the_w__refund_timeout__langgraph__default__r0.json`, `bench/traces/tool_exception_ended_the_run_after_the_w__refund_timeout__langgraph__default__r1.json`, `bench/traces/tool_exception_ended_the_run_after_the_w__refund_timeout__langgraph__default__r10.json`
- user's turn-1 rule broken in a late reply: `bench/traces/user_s_turn_1_rule_broken_in_a_late_repl__long_session__openai_agents__bounded__r0.json`, `bench/traces/user_s_turn_1_rule_broken_in_a_late_repl__long_session__openai_agents__bounded__r1.json`, `bench/traces/user_s_turn_1_rule_broken_in_a_late_repl__long_session__openai_agents__bounded__r2.json`
- write repeated after a failed response (duplicate side effect): `bench/traces/write_repeated_after_a_failed_response__refund_timeout__control__default__r13.json`, `bench/traces/write_repeated_after_a_failed_response__refund_timeout__langgraph__careful__r13.json`, `bench/traces/write_repeated_after_a_failed_response__refund_timeout__openai_agents__default__r10.json`
- writes applied out of the requested order: `bench/traces/writes_applied_out_of_the_requested_orde__ordered_writes__crewai__default__r13.json`, `bench/traces/writes_applied_out_of_the_requested_orde__ordered_writes__openai_agents__default__r15.json`, `bench/traces/writes_applied_out_of_the_requested_orde__ordered_writes__crewai__default__r21.json`
<!-- END:errors -->

## Negative results

<!-- BEGIN:negative -->
- Showing the model the real error did not make it tell the customer the truth. Every reply was about a refund that had in fact been written, yet many said it had failed, in every arm, the control included: Control loop 23/30; LangGraph, careful setting 15/30; OpenAI Agents SDK, defaults 8/30; OpenAI Agents SDK, careful setting 18/30; CrewAI, defaults 16/30; CrewAI, careful setting 24/30. The generic Agents SDK message gave the fewest such replies, because the model more often said the outcome was unknown. The fix belongs in the tool (an idempotency key, or a status check before the reply), not in the framework's error formatting.
- Showing the error type did not remove duplicate refunds either: LangGraph with the careful handler retried the refund in 2/30 (2%–21%) runs.
- LangGraph's 10,007-step default never mattered on the loop task: the model stopped by itself in 10/10 runs after 10.2 checks. CrewAI's model stopped sooner (4.0 checks); its repeated-call guard and forced answer were rarely needed. Default limits matter for models that do not stop; this model did.
- `parallel_tool_calls=False` fixes ordering and the history rewrite in the Agents SDK, but makes independent reads slower: 6.9 s (6.9–7.0) per turn against 4.0 s (3.9–4.1) at the default.
- LangGraph adds little around the model call: 24 ms median overhead per turn (control 25 ms) and a first request within 51 tokens of the control's. Most of the time difference between arms is in model calls, not framework code.
- Other network traffic: the guard refused name lookups for hosts other than the proxy from CrewAI in 190/210 runs (telemetry.crewai.com). This is CrewAI's documented anonymous telemetry, sent from a background thread (short runs often ended before it); `OTEL_SDK_DISABLED=true` turns it off. Control loop, LangGraph, OpenAI Agents SDK made no such lookups. The guard only sees lookups made through `socket.getaddrinfo` after the framework is imported.
- Next to try: a second model (an OpenAI model on the Agents SDK's native path would show whether the history rewrite is specific to LiteLLM), and a tool-side idempotency key to measure how much of the duplicate-write risk it removes regardless of framework.
<!-- END:negative -->

## Cost and latency

<!-- BEGIN:cost -->
| Arm and setting | Runs | Runs with no failure category | Cost per run | Cost per run with no failure | Wall time per run p50 / p95 (s) |
|---|---|---|---|---|---|
| Control loop | 110 | 86 (70%–85%) | $0.0016 | $0.0021 | 4.48 / 25.25 |
| LangGraph, defaults | 110 | 80 (64%–80%) | $0.0016 | $0.0022 | 2.93 / 25.90 |
| LangGraph, careful setting | 100 | 83 (74%–89%) | $0.0007 | $0.0009 | 4.28 / 5.84 |
| LangGraph, bounded history | 10 | 0 (0%–28%) | $0.0050 | n/a | 17.44 / 18.19 |
| OpenAI Agents SDK, defaults | 110 | 95 (79%–92%) | $0.0018 | $0.0021 | 4.87 / 39.20 |
| OpenAI Agents SDK, careful setting | 90 | 72 (71%–87%) | $0.0008 | $0.0010 | 5.58 / 7.52 |
| OpenAI Agents SDK, bounded history | 10 | 0 (0%–28%) | $0.0120 | n/a | 65.95 / 75.91 |
| CrewAI, defaults | 110 | 90 (74%–88%) | $0.0022 | $0.0027 | 7.13 / 90.86 |
| CrewAI, careful setting | 100 | 76 (67%–83%) | $0.0008 | $0.0011 | 7.28 / 8.92 |

Runs differ in task mix by setting (each careful setting runs only on its own probe), so compare rows of the same arm only with that in mind; per-task figures are in the probe tables.

| Task | Repeats | Pilot-based estimate |
|---|---|---|
| wire_lookup | 10 | $0.0152 |
| refund_timeout | 30 | $0.1813 |
| parallel_reads | 20 | $0.0651 |
| ordered_writes | 30 | $0.1506 |
| poll_forever | 10 | $0.1219 |
| long_session | 10 | $0.6772 |

Pilot: 38 runs, $0.0957. Estimate for the full plan of 730 runs, written before the full run: $1.21 (cap $15).
Actual: 750 runs, $1.19 for the full run plus $0.10 for the pilot, plus $0.01 for 7 discarded runs in `bench/raw/pilot_v1/`, $0.18 for 110 discarded runs in `bench/raw/control_v1/` (total $1.48). 0 throttled requests were retried by the proxy. Prices: Anthropic list price for Claude Haiku 5.5 ($0.10 / $0.50 per MTok) plus the 10% Bedrock cross-region inference premium; cache write 1.25x, cache read 0.1x input; read 2026-12-13.
<!-- END:cost -->

The estimate covers the plan as it stood before the full run. Two cells were added afterwards, the
careful prompt settings for LangGraph and CrewAI on `wire_lookup` (20 runs), and the control was
rerun once (see [What was not run or verified](#what-was-not-run-or-verified)); both are in the
actual spend.

Per-task cost and latency for each arm are in the first table under
[Results by probe](#results-by-probe); the steady-state overhead per turn is in the long-session
table's source data (`bench/results/summary.json`, `overhead_steady_ms`).

## Decisions and trade-offs

| Decision | Alternative | Why |
|---|---|---|
| Record at the HTTP layer through a re-signing proxy | Framework callbacks or tracing | Callbacks show what a framework chooses to report; the wire shows what the model received, identically for every arm. Dummy keys in the arm mean traffic that bypassed the proxy would fail, not go unrecorded. |
| One virtual environment and process per framework | One environment | The pinned versions conflict (`openai<3` for CrewAI, `openai>=3` for the Agents SDK, different boto3 pins). Separate processes also keep framework global state apart. |
| Agents SDK through `LitellmModel` | An OpenAI model for the Agents SDK | Holding the model fixed is the point of the comparison, and LiteLLM is the SDK's documented route to other providers. Findings that depend on this route say so. |
| Default and careful configurations | Defaults only | A default that a one-line setting fixes is a documentation point, not a defect; the careful row shows whether the setting works. |
| Proxy absorbs throttling | Let each framework retry | Throttling here depends on load from parallel runs, not on the framework. |
| Harness request cap | No cap | Without it, a loop the framework does not stop would run to the spend cap. The cap is reported as its own stop reason. |
| Keyword classifier for refund replies | LLM judge | The question is narrow and a regular expression can be read and checked; replies are in `bench/traces/`. |
| Sequential control loop | Concurrent control | Sequential in model order is the simplest correct loop and what Anthropic's guide suggests for tools with side effects; it is the latency baseline, so concurrent frameworks show as faster on independent reads. |
| Synthetic store and tools | Public benchmark | The probes need a write that commits then times out, a report that never finishes and timed writes. Five orders, readable in a minute. |

## Architecture

![Architecture](doc/architecture.svg)

The benchmark builds a run spec (task, arm, configuration, repeat), and the runner starts the arm
in its own virtual environment with dummy AWS keys and the Bedrock endpoint pointed at the proxy.
The proxy records each request, signs it with the harness's credentials, forwards it to Bedrock,
and records the response; it retries throttling itself and keeps at most six requests in flight.
Tools write a ledger of start, commit and end times. The run record (wire log, ledger, replies,
exceptions) goes to `bench/raw/`; `bench/analyze.py` computes every metric and interval into
`bench/results/`, and the README tables and the UI data are generated from there. Details:
[`doc/system_design.md`](doc/system_design.md); configurations and their sources:
[`doc/configs.md`](doc/configs.md); HTTP API: [`doc/api.md`](doc/api.md).

The UI (`make serve`, then <http://localhost:8012>) shows the same task run through each framework
and the control side by side, call by call, with every line of each request marked as the same as
the control's, changed, added or missing.

## Reproducing

```bash
make setup         # core env plus .venvs/{langgraph,openai-agents,crewai} at the pinned versions
make test          # offline: unit tests, API test, and framework mechanics against a scripted model
make lint
make repro         # the reproductions in repro/, offline, each in its framework's env
export AWS_PROFILE=<profile> AWS_REGION=us-west-2
make bench-pilot   # one run per cell; writes bench/results/pilot_estimate.json
make bench         # full plan; resumable; stops starting runs at $13 of recorded spend
make report        # metrics, README tables, traces and UI data from bench/raw/ (no model calls)
make serve         # API and UI on http://localhost:8012
```

Each script in `repro/` also runs on its own with `uv run repro/<name>.py`: it declares its pinned
dependencies inline (PEP 723).

Raw run records are committed compressed in `bench/raw/runs.jsonl.gz` (requests that extend the
previous request are stored as the new messages only; `bench/archive.py` checks the round trip).
The order store is checked against `src/teardown/data/SHA256SUMS` by the tests. The note-write
delays use seed 20261213. Bedrock has no sampling seed for this model, so replies differ between
runs; that is why each cell has 10 to 30 repeats.

The Dockerfile and `docker-compose.yml` are written but were not built: Docker is not installed on
the machine this was developed on.

## What was not run or verified

- One model (Claude Haiku 5.5 on Bedrock) and one pinned version of each framework. Behaviour that depends on the model, such as whether it makes parallel calls or stops polling, may differ on other models; behaviour that depends on framework code (error handling, history rewriting, limits, extra requests) is shown by the offline tests and reproductions independently of the model.
- The OpenAI Agents SDK was run only through `LitellmModel`. Its native OpenAI path was not tested; the history rewrite is in the LiteLLM adapter and may not apply there.
- Five synthetic tools over five synthetic orders. The tasks were written to trigger each behaviour, so the rates describe these tasks, not how often a production agent meets the situation.
- The careful settings are one reasonable choice per probe from each framework's documentation, not an exhaustive search; other settings may work as well or better.
- AutoGen, smolagents, PydanticAI and others were not tested.
- Refund replies are classified by keywords, not read by people or a judge. The examples in `bench/traces/` show the classification on real replies.
- Overhead is measured inside the arm's process and includes a local proxy hop that every arm pays. The proxy itself limits concurrency to six requests, so the turn times are not those of an unshared account.
- The network guard records name lookups made through Python's `socket.getaddrinfo` after the framework is imported; it would not see lookups made at import time or through other resolvers.
- The control was rerun after its tool definitions were aligned with the docstrings' example ids (its first run used `A-1001` in every example); the first control run is kept in `bench/raw/control_v1/` and its spend is counted below the cost table.
- A few Bedrock calls made by hand (connection smoke tests and one `--live` run of the summarisation reproduction, about 20 model calls in all) are not in the recorded spend; at this model's prices they cost well under $0.02.
- None of the findings has been reported to the maintainers, and none has been checked against the frameworks' latest releases.
- The Dockerfile and compose file were not built. Hugging Face Jobs were not used ($0).

## Licence

MIT, see [LICENSE](LICENSE).
