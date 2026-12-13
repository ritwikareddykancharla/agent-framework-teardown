# Configurations

Each framework runs at its defaults (only model, tools and system prompt, as in the framework's
quick-start for Bedrock) and, for each probe, with one extra setting that a careful user would add
after reading the framework's documentation. Source references are to the pinned versions as
installed (`.venvs/<framework>/lib/python3.12/site-packages/`).

Versions: langchain 1.6.0, langgraph 1.3.3, langgraph-prebuilt 1.1.3, langchain-core 1.9.4,
langchain-aws 1.10.3; openai-agents 0.27.0 with litellm 1.113.4 and openai 3.68.0; crewai 1.15.52
with boto3 1.43.46. Control: boto3 1.44.23. Python 3.12.14.

## Common construction

| Arm | Construction |
|---|---|
| Control | `boto3` `bedrock-runtime` `converse` loop, `maxTokens` 2048, full history, tool calls run one at a time in the order the model listed them, tool exceptions returned as `toolResult` with `status: "error"` and `"<ExceptionType>: <message>"`, stop with an exception after N model calls (10 by default, 8 in the loop task). |
| LangGraph | `langchain.agents.create_agent(ChatBedrockConverse(model=..., region_name=...), tools=[StructuredTool.from_function(f) ...], system_prompt=..., checkpointer=InMemorySaver())`, one thread id per run. `create_agent` is the LangChain 1.x agent constructor and runs on LangGraph. |
| OpenAI Agents SDK | `Agent(name="Assistant", instructions=..., tools=[function_tool(f) ...], model=LitellmModel("bedrock/<model>"))`, `Runner.run(agent, text, session=SQLiteSession(run_id))`. |
| CrewAI | `Agent(role="Customer support assistant", goal="Resolve the customer's request using the available tools.", backstory=<system prompt>, tools=[tool(f) ...], llm=LLM("bedrock/<model>"))`, one `Task(description=<user message>, expected_output="A reply to the customer.")` in a `Crew` per turn; the 20-turn session uses `Agent.kickoff(messages=<history>)`. CrewAI has no system-prompt parameter, so the system prompt goes in `backstory`. |

## Careful and bounded settings

| Probe | LangGraph | OpenAI Agents SDK | CrewAI |
|---|---|---|---|
| Prompt and overhead | `StructuredTool.from_function(f, parse_docstring=True)` (`langchain_core/tools/structured.py`): the docstring summary becomes the description and each `Args:` entry the parameter's description. Default `parse_docstring=False` sends the whole docstring and no parameter descriptions. | Not run: no setting changes what the default sends beyond what the table in the README shows. | `Agent(respect_context_window=False, use_better_compaction=False)`: no CountTokens request before each model call (`BaseLLM.is_context_window_overflowing_threshold`) or after each tool result (`is_tool_result_overflowing_threshold`, `crewai/llms/base_llm.py`). The cost is losing CrewAI's protection against overflowing the context window. |
| Tool error | `ToolErrorMiddleware(on_error=lambda e, req: f"{type(e).__name__}: {e}")` (`langchain/agents/middleware/tool_error.py`). Default handler: `langgraph/prebuilt/tool_node.py:_default_handle_tool_errors` returns a message only for `ToolInvocationError` and re-raises anything else. | `function_tool(f, failure_error_function=lambda ctx, e: f"{type(e).__name__}: {e}")`. Default: `agents/tool.py:default_tool_error_function` returns "An error occurred while running the tool." | The tool catches its own exception and returns `"ERROR <ExceptionType>: <message>"`. CrewAI has no per-tool error formatter; its default text is "Error executing tool: <message>". |
| Parallel calls | `max_concurrency=1` in the run config, which the tool node's executor honours, so calls run one at a time in model order. | `ModelSettings(parallel_tool_calls=False)`; LiteLLM sends it to Bedrock as `tool_choice: {type: auto, disable_parallel_tool_use: true}`, so the model asks for one tool per response. | `max_usage_count` set on every tool: CrewAI's executor runs native tool calls one at a time when any tool has a usage limit or `result_as_answer`. |
| Loop limit | `ModelCallLimitMiddleware(run_limit=8, exit_behavior="error")` (`langchain/agents/middleware/model_call_limit.py`). Default: recursion limit 10007 (`langgraph/_internal/_config.py`, overridable with `LANGGRAPH_DEFAULT_RECURSION_LIMIT`). | `Runner.run(..., max_turns=8)`. Default: `DEFAULT_MAX_TURNS = 10` (`agents/run_config.py`). | `Agent(max_iter=8)`. Default: `max_iter=25` (`crewai/agents/agent_builder/base_agent.py`), and a repeated-call guard after 5 identical calls with identical results (`MAX_REPEATED_TOOL_CALLS`, `crewai/utilities/agent_utils.py`). |
| Long session (bounded) | `SummarizationMiddleware(model, trigger=("tokens", 3000), keep=("messages", 6))` (`langchain/agents/middleware/summarization.py`). | `SQLiteSession(run_id, session_settings=SessionSettings(limit=8))` (`agents/memory/session_settings.py`): the session returns only the last 8 items. | Not run: the caller passes the history to `kickoff`, so bounding it would be the caller's code, not CrewAI's. |

The bounded settings are not fixes for a defect; they are what a user adds to keep cost flat over a
long session. The drift probe measures what each one drops.
