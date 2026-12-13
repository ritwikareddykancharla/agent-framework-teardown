# /// script
# requires-python = ">=3.12"
# dependencies = ["openai-agents[litellm]==0.27.0", "boto3>=1.43"]
# ///
"""OpenAI Agents SDK 0.27.0: by default the model sees only a generic message when a tool raises.

Seen on: openai-agents 0.27.0 (litellm 1.113.4), model via ``LitellmModel("bedrock/...")``.

``function_tool`` uses ``default_tool_error_function``, whose docstring reads "Return a fixed error
response without exposing the exception to the model." It returns the fixed string printed below.
That is a deliberate choice (exception text can carry internal details), not a bug. The trade-off:
a timeout after a committed write and a validation error reach the model as the same sentence, so
the model cannot tell the user that the refund may have gone through.

With ``failure_error_function`` set (the configuration a careful user would set), the model sees
``TimeoutError: payment service did not respond within 10s``.

    uv run repro/openai_agents_tool_error_text.py [--live]
"""

from __future__ import annotations

import asyncio

from _stub_bedrock import MODEL_ID, show, start, text_step, tool_step

stub = start([tool_step(("issue_refund", {"order_id": "A-1002", "amount": 20.0})),
              text_step("The refund did not go through.")])

from agents import Agent, Runner, function_tool  # noqa: E402
from agents.extensions.models.litellm_model import LitellmModel  # noqa: E402


def issue_refund(order_id: str, amount: float) -> str:
    """Refund an amount on an order."""
    raise TimeoutError("payment service did not respond within 10s")


async def run(**tool_kwargs) -> None:
    agent = Agent(name="Assistant", instructions="You issue refunds.",
                  tools=[function_tool(issue_refund, **tool_kwargs)],
                  model=LitellmModel(model=f"bedrock/{MODEL_ID}"))
    result = await Runner.run(agent, "Refund $20.00 on order A-1002 now.")
    outputs = [i.raw_item.get("output") for i in result.new_items if i.type == "tool_call_output_item"]
    show("tool output the model saw", outputs)
    show("final reply", result.final_output)


print("\n=== default")
asyncio.run(run())
print("\n=== careful: failure_error_function")
if stub:
    stub.requests.clear()
asyncio.run(run(failure_error_function=lambda ctx, e: f"{type(e).__name__}: {e}"))
