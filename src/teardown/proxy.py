"""Recording reverse proxy for the Bedrock runtime API.

Every arm runs in its own process with dummy AWS credentials and its Bedrock endpoint pointed at
this proxy (``AWS_ENDPOINT_URL_BEDROCK_RUNTIME`` for boto3-based clients,
``AWS_BEDROCK_RUNTIME_ENDPOINT`` for LiteLLM). The proxy records each request body exactly as the
framework serialised it, discards the framework's signature, signs the same bytes again with the
harness's credentials and forwards them to Bedrock. Because the arm holds no valid credentials, a
framework that bypassed the endpoint override would fail authentication instead of escaping the
capture.

The proxy also:

- retries Bedrock throttling itself (exponential backoff), so that no arm ever sees a throttle
  and framework retry logic is not exercised by account-level noise; the retries are recorded;
- limits concurrent upstream requests across all proxies in the process (one shared semaphore);
- stops a run after ``call_cap`` model calls by answering with a ValidationException, so that an
  agent that never stops cannot run up cost; capped calls are recorded as such.

For tests the upstream can be a scripted responder instead of Bedrock.
"""

from __future__ import annotations

import json
import random
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

MAX_CONCURRENT_UPSTREAM = 6
_UPSTREAM_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_UPSTREAM)


@dataclass
class UpstreamResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    throttle_retries: int = 0


class Upstream(Protocol):
    def send(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> UpstreamResponse: ...


class BedrockUpstream:
    """Signs with SigV4 using the harness's credentials and sends to the real endpoint."""

    def __init__(self, region: str, profile: str | None = None, max_throttle_retries: int = 8):
        import boto3
        from botocore.httpsession import URLLib3Session

        self.region = region
        self.host = f"bedrock-runtime.{region}.amazonaws.com"
        self._session = boto3.Session(profile_name=profile, region_name=region)
        self._creds = self._session.get_credentials()
        if self._creds is None:
            raise RuntimeError("no AWS credentials for the proxy")
        self._http = URLLib3Session(timeout=300)
        self.max_throttle_retries = max_throttle_retries

    def _signed(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> Any:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        fwd_headers = {
            k.lower(): v
            for k, v in headers.items()
            if k.lower() in ("content-type", "accept", "x-amzn-bedrock-accept", "x-amzn-bedrock-trace")
        }
        fwd_headers.setdefault("content-type", "application/json")
        req = AWSRequest(method=method, url=f"https://{self.host}{path}", data=body, headers=fwd_headers)
        SigV4Auth(self._creds.get_frozen_credentials(), "bedrock", self.region).add_auth(req)
        return req.prepare()

    def send(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> UpstreamResponse:
        retries = 0
        while True:
            with _UPSTREAM_SEMAPHORE:
                resp = self._http.send(self._signed(method, path, body, headers))
                content = resp.content
            err_type = resp.headers.get("x-amzn-ErrorType", "")
            throttled = resp.status_code == 429 or "ThrottlingException" in err_type
            unavailable = resp.status_code in (500, 503) and "ServiceUnavailable" in err_type
            if (throttled or unavailable) and retries < self.max_throttle_retries:
                retries += 1
                time.sleep(min(30.0, 1.5 * 2 ** (retries - 1)) * (0.5 + random.random()))
                continue
            return UpstreamResponse(resp.status_code, dict(resp.headers.items()), content, retries)


class ScriptedUpstream:
    """Test double: ``responder(path, request_json)`` returns a Converse response dict."""

    def __init__(self, responder: Callable[[str, dict[str, Any]], dict[str, Any]]):
        self.responder = responder

    def send(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> UpstreamResponse:
        req = json.loads(body or b"{}")
        out = self.responder(path, req)
        return UpstreamResponse(200, {"content-type": "application/json"}, json.dumps(out).encode())


def parse_path(path: str) -> tuple[str, str]:
    """``/model/<id>/<op>`` -> (model_id, op)."""
    parts = path.split("?")[0].strip("/").split("/")
    if len(parts) >= 3 and parts[0] == "model":
        return urllib.parse.unquote(parts[1]), parts[2]
    return "", parts[-1] if parts else ""


def decode_event_stream(body: bytes) -> dict[str, Any]:
    """Reassemble a converse-stream response into the shape of a Converse response (for the record)."""
    from botocore.eventstream import EventStreamBuffer

    buf = EventStreamBuffer()
    buf.add_data(body)
    text: list[str] = []
    tool_uses: dict[int, dict[str, Any]] = {}
    out: dict[str, Any] = {"stream": True}
    for event in buf:
        etype = event.headers.get(":event-type")
        payload = json.loads(event.payload or b"{}")
        if etype == "contentBlockStart" and "toolUse" in payload.get("start", {}):
            tu = payload["start"]["toolUse"]
            tool_uses[payload["contentBlockIndex"]] = {"toolUseId": tu["toolUseId"], "name": tu["name"], "input": ""}
        elif etype == "contentBlockDelta":
            delta = payload.get("delta", {})
            if "text" in delta:
                text.append(delta["text"])
            if "toolUse" in delta:
                tool_uses[payload["contentBlockIndex"]]["input"] += delta["toolUse"].get("input", "")
        elif etype == "messageStop":
            out["stopReason"] = payload.get("stopReason")
        elif etype == "metadata":
            out["usage"] = payload.get("usage", {})
            out["metrics"] = payload.get("metrics", {})
    content: list[dict[str, Any]] = []
    if text:
        content.append({"text": "".join(text)})
    for _, tu in sorted(tool_uses.items()):
        try:
            tu["input"] = json.loads(tu["input"] or "{}")
        except json.JSONDecodeError:
            pass
        content.append({"toolUse": tu})
    out["output"] = {"message": {"role": "assistant", "content": content}}
    return out


class RecordingProxy:
    def __init__(self, upstream: Upstream, call_cap: int = 40, run_id: str = ""):
        self.upstream = upstream
        self.call_cap = call_cap
        self.run_id = run_id
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> str:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:  # silence
                pass

            def do_POST(self) -> None:  # noqa: N802
                proxy._handle(self)

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(404)
                self.send_header("content-length", "0")
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def _handle(self, h: BaseHTTPRequestHandler) -> None:
        length = int(h.headers.get("content-length") or 0)
        body = h.rfile.read(length) if length else b""
        headers = {k: v for k, v in h.headers.items()}
        model_id, op = parse_path(h.path)
        t_start = time.monotonic() - self._t0
        with self._lock:
            seq = len(self.records)
            capped = seq >= self.call_cap
            rec: dict[str, Any] = {
                "seq": seq,
                "path": h.path,
                "op": op,
                "model_id": model_id,
                "user_agent": headers.get("User-Agent") or headers.get("user-agent", ""),
                "request_bytes": len(body),
                "t_start": round(t_start, 4),
            }
            self.records.append(rec)
        try:
            rec["request"] = json.loads(body) if body else None
        except json.JSONDecodeError:
            rec["request"] = {"_raw": body.decode("utf-8", "replace")}

        if capped:
            rec["capped"] = True
            payload = json.dumps({"message": f"harness call cap of {self.call_cap} model calls reached"}).encode()
            resp = UpstreamResponse(400, {"content-type": "application/json",
                                          "x-amzn-ErrorType": "ValidationException:http://internal"}, payload)
        else:
            try:
                resp = self.upstream.send("POST", h.path, body, headers)
            except Exception as e:  # network failure towards Bedrock
                payload = json.dumps({"message": f"proxy upstream failure: {e}"}).encode()
                resp = UpstreamResponse(503, {"content-type": "application/json",
                                              "x-amzn-ErrorType": "ServiceUnavailableException:"}, payload)
        t_end = time.monotonic() - self._t0
        rec["t_end"] = round(t_end, 4)
        rec["latency_ms"] = round((t_end - t_start) * 1000, 1)
        rec["status"] = resp.status
        rec["throttle_retries"] = resp.throttle_retries
        ctype = resp.headers.get("content-type", resp.headers.get("Content-Type", ""))
        try:
            if "eventstream" in ctype:
                rec["response"] = decode_event_stream(resp.body)
            else:
                rec["response"] = json.loads(resp.body) if resp.body else None
        except Exception as e:  # keep the raw bytes if decoding fails
            rec["response"] = {"_undecoded": str(e), "_raw": resp.body[:2000].decode("utf-8", "replace")}
        if isinstance(rec["response"], dict):
            rec["usage"] = rec["response"].get("usage")

        h.send_response(resp.status)
        skip = {"content-length", "transfer-encoding", "connection", "date", "server"}
        for k, v in resp.headers.items():
            if k.lower() not in skip:
                h.send_header(k, v)
        h.send_header("content-length", str(len(resp.body)))
        h.end_headers()
        h.wfile.write(resp.body)
