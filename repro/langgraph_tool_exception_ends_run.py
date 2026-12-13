# /// script
# requires-python = ">=3.12"
# dependencies = ["langchain==1.6.0", "langgraph==1.3.3", "langchain-core==1.9.4", "langchain-aws==1.10.3"]
# ///
"""LangChain 1.6.0 / LangGraph 1.3.3, ``create_agent``: an exception raised inside a tool ends the run.

Seen on: langchain 1.6.0, langgraph 1.3.3, langchain-core 1.9.4, langchain-aws 1.10.3.

By default the agent's tool node turns only ``ToolInvocationError`` (bad arguments) into a message
for the model; any other exception propagates out of ``invoke``. Here the tool records a refund and
then raises ``TimeoutError`` (the payment service committed but its reply timed out). The caller
gets the exception, the model is never told, and the conversation state ends with an unanswered
tool call. This is documented behaviour, not a bug; it is listed because a timeout after a
committed write is common and the default leaves no trace of the write in the conversation.

Second run: the configuration a careful user would set (``ToolErrorMiddleware``) returns the error
to the model, which can then tell the user the outcome is unknown.

    uv run repro/langgraph_tool_exception_ends_run.py [--live]
"""

from __future__ import annotations

from _stub_bedrock import MODEL_ID, REGION, show, start, text_step, tool_step

stub = start([tool_step(("issue_refund", {"order_id": "A-1002", "amount": 20.0})),
              text_step("I could not confirm the refund.")])

from langchain.agents import create_agent  # noqa: E402
from langchain_aws import ChatBedrockConverse  # noqa: E402

ledger: list[str] = []


def issue_refund(order_id: str, amount: float) -> str:
    """Refund an amount on an order."""
    ledger.append(f"refund {order_id} {amount}")  # the write commits ...
    raise TimeoutError("payment service did not respond within 10s")  # ... then the reply times out


def run(middleware: list) -> None:
    ledger.clear()
    model = ChatBedrockConverse(model=MODEL_ID, region_name=REGION)
    agent = create_agent(model, tools=[issue_refund], system_prompt="You issue refunds.", middleware=middleware)
    try:
        out = agent.invoke({"messages": [{"role": "user", "content": "Refund $20.00 on order A-1002 now."}]})
        show("returned normally; last message", out["messages"][-1].content)
        show("tool message the model saw", [m.content for m in out["messages"] if m.type == "tool"])
    except Exception as e:
        show("invoke raised", f"{type(e).__name__}: {e}")
    show("ledger (writes that committed)", ledger)


print("\n=== default")
run([])

print("\n=== careful: ToolErrorMiddleware")
from langchain.agents.middleware import ToolErrorMiddleware  # noqa: E402

if stub:
    stub.requests.clear()
run([ToolErrorMiddleware(on_error=lambda e, req: f"{type(e).__name__}: {e}")])
