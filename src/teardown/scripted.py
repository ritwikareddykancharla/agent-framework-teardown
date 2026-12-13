"""Scripted stand-in for the Bedrock Converse API, used only by tests and the offline repro mode.

Nothing produced with it appears in the results. It answers each model call with the next step
of a fixed plan: either a set of tool calls or a final text.
"""

from __future__ import annotations

import json
import threading
from typing import Any


def converse_response(content: list[dict[str, Any]], stop: str, req: dict[str, Any]) -> dict[str, Any]:
    in_tokens = max(1, len(json.dumps(req)) // 4)
    out_tokens = max(1, len(json.dumps(content)) // 4)
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": {"inputTokens": in_tokens, "outputTokens": out_tokens, "totalTokens": in_tokens + out_tokens},
        "metrics": {"latencyMs": 1},
    }


class Plan:
    """Steps: ``{"tools": [(name, input), ...]}`` or ``{"text": "..."}``. The last step repeats."""

    def __init__(self, steps: list[dict[str, Any]]):
        self.steps = steps
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, path: str, req: dict[str, Any]) -> dict[str, Any]:
        if path.rstrip("/").endswith("count-tokens"):
            return {"inputTokens": max(1, len(json.dumps(req)) // 4)}
        with self._lock:
            n = self.calls
            self.calls += 1
        step = self.steps[min(n, len(self.steps) - 1)]
        if "tools" in step:
            content: list[dict[str, Any]] = [{"text": step.get("preamble", "Let me check.")}]
            for k, (name, inp) in enumerate(step["tools"]):
                content.append({"toolUse": {"toolUseId": f"tooluse_{n}_{k}", "name": name, "input": inp}})
            return converse_response(content, "tool_use", req)
        return converse_response([{"text": step["text"]}], "end_turn", req)
