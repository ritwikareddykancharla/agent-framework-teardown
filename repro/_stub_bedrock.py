"""A scripted Bedrock Converse endpoint for the offline reproductions (standard library only).

Each reproduction points its framework's normal Bedrock client at this server, so the framework code
under test is the code a user runs; only the model is replaced by a fixed script. Pass ``--live`` to
a reproduction to use real Bedrock instead (needs AWS credentials; each script costs under $0.01).
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL_ID = os.environ.get("REPRO_MODEL_ID", "us.anthropic.claude-haiku-5-5")
REGION = os.environ.get("AWS_REGION", "us-west-2")
LIVE = "--live" in sys.argv


def tool_step(*calls: tuple[str, dict[str, Any]], text: str = "Let me check.") -> dict[str, Any]:
    return {"tools": list(calls), "text": text}


def text_step(text: str, reasoning: bool = False) -> dict[str, Any]:
    """A final text reply; with ``reasoning`` it is preceded by a signed reasoning block, as Claude
    models with extended or adaptive thinking return."""
    return {"final": text, "reasoning": reasoning}


class Stub:
    """Answers model calls with the next scripted step (the last step repeats) and keeps every request."""

    def __init__(self, steps: list[dict[str, Any]]):
        self.steps = steps
        self.requests: list[dict[str, Any]] = []  # Converse requests
        self.count_tokens: list[dict[str, Any]] = []  # CountTokens requests
        self._lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                if self.path.rstrip("/").endswith("count-tokens"):
                    stub.count_tokens.append(body)
                    out: dict[str, Any] = {"inputTokens": len(json.dumps(body)) // 4}
                else:
                    out = stub._answer(body)
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def _answer(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            n = len(self.requests)
            self.requests.append(req)
        step = self.steps[min(n, len(self.steps) - 1)]
        if "tools" in step:
            content: list[dict[str, Any]] = [{"text": step["text"]}]
            for k, (name, inp) in enumerate(step["tools"]):
                content.append({"toolUse": {"toolUseId": f"call_{n}_{k}", "name": name, "input": inp}})
            stop = "tool_use"
        else:
            content, stop = [{"text": step["final"]}], "end_turn"
            if step.get("reasoning"):
                content.insert(0, {"reasoningContent": {"reasoningText": {
                    "text": "Thinking about the answer.", "signature": f"stub-signature-{n}"}}})
        return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
                "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120}, "metrics": {"latencyMs": 1}}


def start(steps: list[dict[str, Any]]) -> Stub | None:
    """Start the stub and point boto3 and LiteLLM at it, unless ``--live`` was given."""
    os.environ.setdefault("AWS_REGION", REGION)
    os.environ.setdefault("AWS_DEFAULT_REGION", REGION)
    if LIVE:
        print(f"[live Bedrock, model {MODEL_ID}]")
        return None
    stub = Stub(steps)
    for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN"):
        os.environ.pop(var, None)
    os.environ.update({
        "AWS_ACCESS_KEY_ID": "AKIDREPROSTUB0000000", "AWS_SECRET_ACCESS_KEY": "stub", "AWS_REGION_NAME": REGION,
        "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": stub.url, "AWS_BEDROCK_RUNTIME_ENDPOINT": stub.url,
    })
    print(f"[scripted model at {stub.url}; pass --live for real Bedrock]")
    return stub


def show(label: str, value: Any) -> None:
    text = value if isinstance(value, str) else json.dumps(value, indent=1, default=str)
    print(f"\n--- {label}\n{text}")
