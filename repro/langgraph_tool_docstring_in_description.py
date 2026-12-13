# /// script
# requires-python = ">=3.12"
# dependencies = ["langchain==1.6.0", "langgraph==1.3.3", "langchain-core==1.9.4", "langchain-aws==1.10.3"]
# ///
"""LangChain 1.6.0: by default a tool's whole docstring, ``Args:`` block and source indentation
included, becomes the tool description, and the parameters get no descriptions.

Seen on: langchain-core 1.9.4, langchain 1.6.0, langchain-aws 1.10.3.

``StructuredTool.from_function`` has ``parse_docstring=False`` by default. The Bedrock request then
carries the raw docstring as the description and a parameter schema with types only. With
``parse_docstring=True`` (the setting a careful user would add) the summary line becomes the
description and each ``Args`` entry becomes the parameter's description, which is the shape of a
hand-written tool definition. Documented behaviour, not a bug. CrewAI 1.15.52 sends the same raw
docstring (see the README); it has no equivalent switch on ``@tool``.

    uv run repro/langgraph_tool_docstring_in_description.py
"""

from __future__ import annotations

import json

from _stub_bedrock import MODEL_ID, REGION, show, start, text_step

stub = start([text_step("ok")])

from langchain.agents import create_agent  # noqa: E402
from langchain_aws import ChatBedrockConverse  # noqa: E402
from langchain_core.tools import StructuredTool  # noqa: E402


def issue_refund(order_id: str, amount: float) -> str:
    """Refund an amount in US dollars to the customer's original payment method.

    Args:
        order_id: The order id, for example "A-1002".
        amount: The amount to refund in US dollars.
    """
    return "ok"


for parse in (False, True):
    if stub is None:
        raise SystemExit("this reproduction reads the request from the stub; run it without --live")
    stub.requests.clear()
    tool = StructuredTool.from_function(issue_refund, parse_docstring=parse)
    agent = create_agent(ChatBedrockConverse(model=MODEL_ID, region_name=REGION), tools=[tool])
    agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
    spec = stub.requests[0]["toolConfig"]["tools"][0]["toolSpec"]
    show(f"parse_docstring={parse}: description", json.dumps(spec["description"]))
    show(f"parse_docstring={parse}: input schema", spec["inputSchema"]["json"])
