"""LangGraph arm: ``langchain.agents.create_agent`` (LangChain 1.x, runs on LangGraph) with
``ChatBedrockConverse`` from langchain-aws.

``create_agent`` is the agent constructor LangChain 1.x documents; it replaced
``langgraph.prebuilt.create_react_agent``. Multi-turn runs use LangGraph's in-memory checkpointer
with one thread id per run, which is the documented way to keep a conversation.

Configs (``spec["config"]``):

- ``default``: nothing beyond model, tools and system prompt.
- ``careful``: the setting a careful user would add for the probe at hand:
  wire      -> ``StructuredTool.from_function(..., parse_docstring=True)``;
  tool_error -> ``ToolErrorMiddleware`` returning the exception type and message to the model;
  parallel  -> ``max_concurrency=1`` in the run config, so tool calls run one at a time;
  max_iter  -> ``ModelCallLimitMiddleware(run_limit=N, exit_behavior="error")``.
- ``bounded`` (drift probe): ``SummarizationMiddleware`` with a token trigger and the last
  messages kept, the documented way to bound history.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from teardown.adapters.common import main

DISTS = ("langchain", "langgraph", "langchain-core", "langchain-aws", "boto3")


def _build(spec: dict[str, Any], tools: list[Callable[..., str]]) -> tuple[Any, dict[str, Any]]:
    from langchain.agents import create_agent
    from langchain_aws import ChatBedrockConverse
    from langchain_core.tools import StructuredTool
    from langgraph.checkpoint.memory import InMemorySaver

    probe, config = spec["probe"], spec["config"]
    params = spec.get("params", {})
    model = ChatBedrockConverse(model=spec["model_id"], region_name=spec["region"])
    # careful (wire probe): parse the Google-style docstring into parameter descriptions
    parse = config == "careful" and probe == "wire"
    lc_tools = [StructuredTool.from_function(t, parse_docstring=parse) for t in tools]
    middleware: list[Any] = []
    run_config: dict[str, Any] = {"configurable": {"thread_id": spec["run_id"]}}

    if config == "careful" and probe == "tool_error":
        from langchain.agents.middleware import ToolErrorMiddleware

        middleware.append(ToolErrorMiddleware(on_error=lambda e, req: f"{type(e).__name__}: {e}"))
    if config == "careful" and probe == "parallel":
        run_config["max_concurrency"] = 1
    if config == "careful" and probe == "max_iter":
        from langchain.agents.middleware import ModelCallLimitMiddleware

        middleware.append(ModelCallLimitMiddleware(run_limit=int(params["max_iterations"]), exit_behavior="error"))
    if config == "bounded":
        from langchain.agents.middleware import SummarizationMiddleware

        middleware.append(
            SummarizationMiddleware(
                model=model,
                trigger=("tokens", int(params["memory_tokens"])),
                keep=("messages", int(params["memory_keep_messages"])),
            )
        )
    agent = create_agent(
        model, tools=lc_tools, system_prompt=spec["system"], middleware=middleware, checkpointer=InMemorySaver()
    )
    return agent, run_config


def run_turn(spec: dict[str, Any], tools: list[Callable[..., str]], i: int, text: str, state: dict[str, Any]) -> str:
    out = state["agent"].invoke({"messages": [{"role": "user", "content": text}]}, config=state["run_config"])
    last = out["messages"][-1]
    content = last.content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)


def setup(spec: dict[str, Any], tools: list[Callable[..., str]], state: dict[str, Any]) -> None:
    state["agent"], state["run_config"] = _build(spec, tools)


if __name__ == "__main__":
    main(run_turn, DISTS, setup)
