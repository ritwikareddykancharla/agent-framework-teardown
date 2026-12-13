# /// script
# requires-python = ">=3.12"
# dependencies = ["crewai[bedrock]==1.15.52"]
# ///
"""CrewAI 1.15.52 with Bedrock: extra CountTokens requests before model calls and after tool results.

Seen on: crewai 1.15.52, ``LLM("bedrock/...")``.

With the defaults ``respect_context_window=True`` and ``use_better_compaction=True``, CrewAI checks
the size of each pending request (``BaseLLM.is_context_window_overflowing_threshold``) and of each
tool result (``is_tool_result_overflowing_threshold``) before going on. On Bedrock both checks call
the CountTokens API, so each is a network round trip that adds latency to every turn (it is not
billed). This is documented behaviour that protects long runs from overflowing the context window,
not a bug. Setting both flags to False removes the requests; the cost is losing that protection.

The script counts the requests of each kind for a one-lookup task, defaults against both flags off.

    uv run repro/crewai_count_tokens_requests.py [--live]
"""

from __future__ import annotations

from _stub_bedrock import LIVE, MODEL_ID, show, start, text_step, tool_step

stub = start([tool_step(("get_shipping_status", {"order_id": "A-1001"})), text_step("In transit with UPS.")])

from crewai import LLM, Agent, Crew, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402


@tool
def get_shipping_status(order_id: str) -> str:
    """Return the carrier and current shipping status of an order."""
    return '{"carrier": "UPS", "status": "in transit"}'


def run(**agent_kwargs) -> None:
    if stub:
        stub.requests.clear()
        stub.count_tokens.clear()
    agent = Agent(role="Assistant", goal="Answer the user.", backstory="You look up shipping.",
                  tools=[get_shipping_status], llm=LLM(model=f"bedrock/{MODEL_ID}"), verbose=False, **agent_kwargs)
    task = Task(description="Where is order A-1001?", expected_output="A reply.", agent=agent)
    out = Crew(agents=[agent], tasks=[task], verbose=False).kickoff()
    show("reply", str(out.raw))
    if stub:
        show("requests to Bedrock", {"Converse": len(stub.requests), "CountTokens": len(stub.count_tokens)})


print("\n=== defaults")
run()
print("\n=== respect_context_window=False, use_better_compaction=False")
run(respect_context_window=False, use_better_compaction=False)
if LIVE:
    print("live mode: compare the two runs' latency; request kinds are visible only with the stub")
