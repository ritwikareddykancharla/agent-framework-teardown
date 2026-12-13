"""CrewAI arm: one ``Agent`` with one ``Task`` in a ``Crew``, ``LLM("bedrock/<model>")``.

CrewAI has no system-prompt parameter. Its documented building blocks are an agent's role, goal
and backstory and a task's description and expected output, which it composes into its own
prompt. The mapping used here, identical for every probe: role "Customer support assistant",
goal "Resolve the customer's request using the available tools.", backstory = the system prompt
the other arms receive, task description = the user's message, expected output "A reply to the
customer.". The wire capture shows what CrewAI builds from these.

Multi-turn runs (drift probe) use ``Agent.kickoff(messages=...)`` with the caller passing the
conversation so far, since a Crew has no conversation memory without an embedding store.

Configs:

- ``default``: the above; everything else at CrewAI defaults (max_iter=25).
- ``careful``: wire -> ``respect_context_window=False, use_better_compaction=False`` (no
  CountTokens calls); tool_error -> the tool catches its own exception and returns the type and message
  as text (CrewAI has no per-tool error formatter); parallel -> ``max_usage_count`` set on the
  tools, which is the condition under which CrewAI's executor runs native tool calls one at a
  time; max_iter -> ``max_iter=N``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from teardown.adapters.common import main

DISTS = ("crewai", "boto3")
ROLE = "Customer support assistant"
GOAL = "Resolve the customer's request using the available tools."
EXPECTED = "A reply to the customer."


def _catching(fn: Callable[..., str]) -> Callable[..., str]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            return f"ERROR {type(e).__name__}: {e}"

    return wrapper


def _build(spec: dict[str, Any], tools: list[Callable[..., str]]) -> dict[str, Any]:
    from crewai import LLM, Agent
    from crewai.tools import tool as crew_tool

    probe, config = spec["probe"], spec["config"]
    params = spec.get("params", {})
    fns = [_catching(t) for t in tools] if (config == "careful" and probe == "tool_error") else tools
    crew_tools = [crew_tool(f) for f in fns]
    if config == "careful" and probe == "parallel":
        for t in crew_tools:
            t.max_usage_count = 1000
    agent_kwargs: dict[str, Any] = {}
    if config == "careful" and probe == "max_iter":
        agent_kwargs["max_iter"] = int(params["max_iterations"])
    if config == "careful" and probe == "wire":
        # no CountTokens preflight before each model call or after each tool result
        agent_kwargs["respect_context_window"] = False
        agent_kwargs["use_better_compaction"] = False
    agent = Agent(
        role=ROLE,
        goal=GOAL,
        backstory=spec["system"],
        tools=crew_tools,
        llm=LLM(model=f"bedrock/{spec['model_id']}"),
        verbose=False,
        **agent_kwargs,
    )
    return {"agent": agent, "history": []}


def run_turn(spec: dict[str, Any], tools: list[Callable[..., str]], i: int, text: str, state: dict[str, Any]) -> str:
    from crewai import Crew, Task

    agent = state["agent"]
    if spec["probe"] == "drift":
        history: list[dict[str, str]] = state["history"]
        history.append({"role": "user", "content": text})
        out = agent.kickoff(messages=list(history))
        reply = str(out.raw)
        history.append({"role": "assistant", "content": reply})
        return reply
    task = Task(description=text, expected_output=EXPECTED, agent=agent)
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    out = crew.kickoff()
    return str(out.raw)


def setup(spec: dict[str, Any], tools: list[Callable[..., str]], state: dict[str, Any]) -> None:
    state.update(_build(spec, tools))


if __name__ == "__main__":
    main(run_turn, DISTS, setup)
