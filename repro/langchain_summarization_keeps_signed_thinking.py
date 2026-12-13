# /// script
# requires-python = ">=3.12"
# dependencies = ["langchain==1.6.0", "langgraph==1.3.3", "langchain-core==1.9.4", "langchain-aws==1.10.3"]
# ///
"""LangChain 1.6.0 ``SummarizationMiddleware`` keeps signed thinking blocks after rewriting the
history before them; with Claude Haiku 5.5 on Bedrock the next request can be rejected.

Seen on: langchain 1.6.0, langchain-core 1.9.4, langchain-aws 1.10.3, Claude Haiku 5.5 on Bedrock.

When the trigger is reached, the middleware replaces the older messages with one summary message
and keeps the last N messages unchanged. A kept assistant message can carry a reasoning block
(Claude's thinking, with a signature). The model's thinking signature is bound to the conversation
it was produced in, so after the prefix is rewritten Bedrock can answer with a ValidationException:
"Invalid `signature` in `thinking` block. The block is bound to a different conversation." The
run then ends with that exception. Stripping reasoning blocks from kept messages (or keeping the
cut at a point after which no earlier thinking is replayed) would avoid it.

This looks like a real bug in how the middleware interacts with signed thinking, and it has not
been reported to the maintainers. Offline, the script shows the mechanism: the request after
summarisation still contains a reasoning block that was produced before the summary. With
``--live`` it runs the same session against Bedrock and reports whether the request was rejected;
whether a kept message carries thinking depends on the model, so a live run may need a few tries.

    uv run repro/langchain_summarization_keeps_signed_thinking.py [--live]
"""

from __future__ import annotations

from _stub_bedrock import MODEL_ID, REGION, show, start, text_step

stub = start([text_step("Order noted. Ref: CASE-5521", reasoning=True)])

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import SummarizationMiddleware  # noqa: E402
from langchain_aws import ChatBedrockConverse  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402


def get_order(order_id: str) -> str:
    """Look up an order by its id and return its items, total and status."""
    return f'{{"order_id": "{order_id}", "total_usd": 48.0, "status": "shipped"}}'


model = ChatBedrockConverse(model=MODEL_ID, region_name=REGION)
agent = create_agent(
    model, tools=[get_order], system_prompt="You are a support assistant. Think before answering.",
    middleware=[SummarizationMiddleware(model=model, trigger=("tokens", 600), keep=("messages", 4))],
    checkpointer=InMemorySaver(),
)
cfg = {"configurable": {"thread_id": "repro"}}
questions = [f"Look up order A-100{i % 5 + 1} and tell me its total and status. Explain briefly." for i in range(14)]
for turn, q in enumerate(questions, 1):
    try:
        agent.invoke({"messages": [{"role": "user", "content": q}]}, cfg)
    except Exception as e:
        show(f"turn {turn}: invoke raised", f"{type(e).__name__}: {str(e)[:400]}")
        break
else:
    show("result", "no request was rejected in this session")

if stub:
    for i, req in enumerate(stub.requests):
        msgs = req.get("messages", [])
        first = msgs[0]["content"][0].get("text", "") if msgs else ""
        if first.startswith("Here is a summary"):
            carried = [j for j, m in enumerate(msgs) if any("reasoningContent" in b for b in m["content"])]
            show(f"request {i + 1} after summarisation", {
                "messages": len(msgs), "messages with a reasoning block from before the summary": carried})
            break
    else:
        show("note", "summarisation did not trigger; lower the token trigger")
