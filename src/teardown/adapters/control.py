"""Control arm: a plain tool loop on the Bedrock Converse API, about 60 lines.

It is what a competent engineer writes first without a framework: the caller's system prompt
verbatim, hand-written tool specs, the full history on every call, tool calls executed one at a
time in the order the model listed them, all results returned in one message, a tool exception
returned to the model as an error result with its type and message, and an explicit exception
when the iteration limit is reached. It has no trimming, no retries of its own and no
summarisation.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import boto3

from teardown.adapters.common import main
from teardown.tools_impl import tool_specs_for_control

MAX_TOKENS = 2048


class MaxIterationsReached(RuntimeError):
    pass


def run_turn(spec: dict[str, Any], tools: list[Callable[..., str]], i: int, text: str, state: dict[str, Any]) -> str:
    client = state["client"]
    messages: list[dict[str, Any]] = state["messages"]
    by_name = {t.__name__: t for t in tools}
    max_iterations = int(spec.get("params", {}).get("max_iterations", 10))

    messages.append({"role": "user", "content": [{"text": text}]})
    for _ in range(max_iterations):
        resp = client.converse(
            modelId=spec["model_id"],
            system=[{"text": spec["system"]}],
            messages=messages,
            toolConfig={"tools": tool_specs_for_control()},
            inferenceConfig={"maxTokens": MAX_TOKENS},
        )
        msg = resp["output"]["message"]
        messages.append(msg)
        calls = [b["toolUse"] for b in msg["content"] if "toolUse" in b]
        if resp["stopReason"] != "tool_use" or not calls:
            return "".join(b.get("text", "") for b in msg["content"])
        results = []
        for call in calls:  # sequential, in the order the model listed them
            try:
                out = by_name[call["name"]](**call["input"])
                results.append({"toolResult": {"toolUseId": call["toolUseId"], "content": [{"text": out}]}})
            except Exception as e:
                results.append({"toolResult": {"toolUseId": call["toolUseId"], "status": "error",
                                               "content": [{"text": f"{type(e).__name__}: {e}"}]}})
        messages.append({"role": "user", "content": results})
    raise MaxIterationsReached(f"no final answer after {max_iterations} model calls")


def setup(spec: dict[str, Any], tools: list[Callable[..., str]], state: dict[str, Any]) -> None:
    state["client"] = boto3.client("bedrock-runtime", region_name=spec["region"])
    state["messages"] = []


if __name__ == "__main__":
    assert os.environ.get("AWS_ENDPOINT_URL_BEDROCK_RUNTIME"), "run through teardown.runner"
    main(run_turn, ("boto3", "botocore"), setup)
