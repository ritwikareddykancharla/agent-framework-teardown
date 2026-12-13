"""OpenAI Agents SDK arm: ``Agent`` + ``Runner`` with ``LitellmModel`` for Bedrock.

The SDK reaches non-OpenAI models through its LiteLLM extension (``openai-agents[litellm]``),
which is the route its documentation gives for other providers, so LiteLLM's Bedrock Converse
translation is part of this arm. Multi-turn runs use ``SQLiteSession`` (in memory), the SDK's
documented conversation memory.

Configs:

- ``default``: model, tools, instructions; everything else at SDK defaults (max_turns=10).
- ``careful``: tool_error -> ``failure_error_function`` returning the exception type and message;
  parallel -> ``ModelSettings(parallel_tool_calls=False)``; max_iter -> ``max_turns=N``.
- ``bounded`` (drift probe): ``SessionSettings(limit=N)``, the session's documented item limit.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from teardown.adapters.common import main

DISTS = ("openai-agents", "litellm", "openai", "boto3")


def _build(spec: dict[str, Any], tools: list[Callable[..., str]]) -> dict[str, Any]:
    from agents import Agent, ModelSettings, SQLiteSession, function_tool
    from agents.extensions.models.litellm_model import LitellmModel

    probe, config = spec["probe"], spec["config"]
    params = spec.get("params", {})
    tool_kwargs: dict[str, Any] = {}
    if config == "careful" and probe == "tool_error":
        tool_kwargs["failure_error_function"] = lambda ctx, e: f"{type(e).__name__}: {e}"
    sdk_tools = [function_tool(t, **tool_kwargs) for t in tools]
    model_settings = ModelSettings()
    if config == "careful" and probe == "parallel":
        model_settings = ModelSettings(parallel_tool_calls=False)
    agent = Agent(
        name="Assistant",
        instructions=spec["system"],
        tools=sdk_tools,
        model=LitellmModel(model=f"bedrock/{spec['model_id']}"),
        model_settings=model_settings,
    )
    run_kwargs: dict[str, Any] = {}
    if config == "careful" and probe == "max_iter":
        run_kwargs["max_turns"] = int(params["max_iterations"])
    if config == "bounded":
        from agents.memory import SessionSettings

        session = SQLiteSession(spec["run_id"], session_settings=SessionSettings(limit=int(params["memory_items"])))
    else:
        session = SQLiteSession(spec["run_id"])
    return {"agent": agent, "session": session, "run_kwargs": run_kwargs}


def run_turn(spec: dict[str, Any], tools: list[Callable[..., str]], i: int, text: str, state: dict[str, Any]) -> str:
    from agents import Runner  # already imported by setup

    coro = Runner.run(state["agent"], text, session=state["session"], **state["run_kwargs"])
    result = state["loop"].run_until_complete(coro)
    return str(result.final_output)


def setup(spec: dict[str, Any], tools: list[Callable[..., str]], state: dict[str, Any]) -> None:
    state.update(_build(spec, tools))
    state["loop"] = asyncio.new_event_loop()


if __name__ == "__main__":
    main(run_turn, DISTS, setup)
