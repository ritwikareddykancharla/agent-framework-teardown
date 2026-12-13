# /// script
# requires-python = ">=3.12"
# dependencies = ["openai-agents[litellm]==0.27.0", "boto3>=1.43"]
# ///
"""OpenAI Agents SDK 0.27.0 with ``LitellmModel`` and a Claude model: one parallel tool-call turn is
replayed to the model as several single-call turns.

Seen on: openai-agents 0.27.0, litellm 1.113.4, Bedrock Converse.

When the model name contains "anthropic", "claude" or "gemini", ``LitellmModel`` passes the history
through ``_fix_tool_message_ordering`` (agents/extensions/models/litellm_model.py). That method
gives each tool call its own assistant message, followed by its own tool result. So a turn in which
the model asked for three lookups at once is sent back as three assistant/user pairs, with the text
kept only on the first. Anthropic's parallel tool use guide lists "a separate user message for each
tool result" as the most common formatting mistake and says it "teaches" Claude to avoid parallel
calls (https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use).

This looks like a real bug in the LiteLLM extension, not a configuration matter: the method exists to
put each result right after its call, and keeping the calls together followed by one message with
all results would meet that need. It has not been reported to the maintainers.

The script prints the messages of the second model request as they reach the Converse API.

    uv run repro/openai_agents_parallel_history_split.py [--live]
"""

from __future__ import annotations

import asyncio

from _stub_bedrock import MODEL_ID, show, start, text_step, tool_step

stub = start([tool_step(*[("get_shipping_status", {"order_id": o}) for o in ("A-1001", "A-1002", "A-1003")]),
              text_step("All three looked up.")])

from agents import Agent, Runner, function_tool  # noqa: E402
from agents.extensions.models.litellm_model import LitellmModel  # noqa: E402


def get_shipping_status(order_id: str) -> str:
    """Get the shipping status of an order."""
    return f'{{"order_id": "{order_id}", "status": "in transit"}}'


async def main() -> None:
    agent = Agent(name="Assistant", instructions="You look up shipping.", tools=[function_tool(get_shipping_status)],
                  model=LitellmModel(model=f"bedrock/{MODEL_ID}"))
    await Runner.run(agent, "Where are orders A-1001, A-1002 and A-1003?")


asyncio.run(main())
if stub:
    second = stub.requests[1]["messages"]
    shape = []
    for m in second:
        kinds = [next(iter(b)) for b in m["content"]]
        shape.append(f'{m["role"]:9} {kinds}')
    show("messages in the second request (role, content blocks)", "\n".join(shape))
    n_assistant = sum(1 for m in second if any("toolUse" in b for b in m["content"]))
    show("assistant messages carrying the 3 tool calls", n_assistant)
else:
    print("live mode: see the wire capture in bench/traces for the request bodies")
