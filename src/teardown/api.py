"""HTTP service: serves the UI and exposes the core operation (run one task through one arm, with
the wire captured) plus read access to the stored results.

    uv run uvicorn teardown.api:app --port 8012

``POST /api/run`` uses the scripted model unless ``TEARDOWN_ALLOW_BEDROCK=1`` is set and the request
asks for ``"model": "bedrock"``; scripted runs show mechanics only and are labelled as such.
"""

from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from teardown.metrics import measure
from teardown.probes import ALL_ARMS, REGION, TASKS_BY_ID, spec_for
from teardown.proxy import BedrockUpstream, ScriptedUpstream
from teardown.runner import ROOT, arm_available, run_one
from teardown.scripted import DEMO_PLANS, Plan
from teardown.wire import compare, model_calls, request_lines, response_text, response_tool_uses

RESULTS = ROOT / "bench" / "results"
UI = ROOT / "ui"

app = FastAPI(title="agent-framework-teardown", version="1.0.0")


class RunRequest(BaseModel):
    task_id: str = Field(examples=["refund_timeout"])
    arm: Literal["control", "langgraph", "openai_agents", "crewai"]
    config: str = "default"
    model: Literal["scripted", "bedrock"] = "scripted"


@lru_cache(maxsize=1)
def _summary() -> dict[str, Any]:
    p = RESULTS / "summary.json"
    if not p.exists():
        raise HTTPException(404, "no results yet: run `make bench` then `make report`")
    return json.loads(p.read_text())


@lru_cache(maxsize=1)
def _runs() -> list[dict[str, Any]]:
    p = RESULTS / "runs.json"
    return json.loads(p.read_text()) if p.exists() else []


def wire_view(rec: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "seq": c["seq"], "op": c["op"], "status": c.get("status"), "latency_ms": c.get("latency_ms"),
            "usage": c.get("usage"), "lines": [{"label": a, "text": b} for a, b in request_lines(c.get("request"))],
            "response_text": response_text(c), "response_tool_uses": response_tool_uses(c),
        }
        for c in rec["calls"]
    ]


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "arms_installed": {a: arm_available(a) for a in ALL_ARMS}}


@app.get("/api/tasks")
def tasks() -> list[dict[str, Any]]:
    return [{"task_id": t.task_id, "probe": t.probe, "question": t.question, "turns": len(t.turns),
             "configs": {a: list(t.arm_configs(a)) for a in ALL_ARMS}} for t in TASKS_BY_ID.values()]


@app.get("/api/summary")
def summary() -> dict[str, Any]:
    return _summary()


@app.get("/api/runs")
def runs(task_id: str | None = None, arm: str | None = None, config: str | None = None) -> list[dict[str, Any]]:
    out = _runs()
    for key, val in (("task_id", task_id), ("arm", arm), ("config", config)):
        if val is not None:
            out = [m for m in out if m[key] == val]
    return out


@app.post("/api/run")
def run(req: RunRequest) -> dict[str, Any]:
    task = TASKS_BY_ID.get(req.task_id)
    if task is None:
        raise HTTPException(404, f"unknown task {req.task_id}")
    if req.config not in task.arm_configs(req.arm):
        raise HTTPException(422, f"config {req.config!r} not defined for {req.arm} on {req.task_id}")
    if not arm_available(req.arm):
        raise HTTPException(503, f"environment for {req.arm} not installed (make setup)")
    if req.model == "bedrock":
        if os.environ.get("TEARDOWN_ALLOW_BEDROCK") != "1":
            raise HTTPException(403, "Bedrock runs are disabled; set TEARDOWN_ALLOW_BEDROCK=1")
        upstream: Any = BedrockUpstream(REGION, os.environ.get("AWS_PROFILE"))
    else:
        upstream = ScriptedUpstream(Plan(DEMO_PLANS[req.task_id]))
    spec = spec_for(task, req.arm, req.config, 0)
    spec["run_id"] = f"api__{spec['run_id']}"
    with tempfile.TemporaryDirectory() as d:
        rec = run_one(spec, upstream, Path(d), call_cap=task.call_cap, timeout_s=600)
    return {
        "model": req.model,
        "note": "scripted model: shows framework mechanics only" if req.model == "scripted" else "live Bedrock run",
        "metrics": measure(rec),
        "result": rec["result"],
        "ledger": rec["ledger"],
        "calls": wire_view(rec),
        "first_request_vs_control": _vs_stored_control(req.task_id, rec),
    }


def _vs_stored_control(task_id: str, rec: dict[str, Any]) -> list[dict[str, str]]:
    """Diff the first request against the control's first request stored with the published results."""
    p = UI / "data" / "control_first_requests.json"
    calls = model_calls(rec)
    if not p.exists() or not calls:
        return []
    ctl = json.loads(p.read_text()).get(task_id)
    return compare(calls[0]["request"], ctl) if ctl else []


if (UI / "index.html").exists():
    app.mount("/data", StaticFiles(directory=UI / "data"), name="data")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(UI / "index.html")

    @app.get("/{name}")
    def asset(name: str) -> FileResponse:
        p = UI / name
        if name not in ("app.js", "styles.css") or not p.exists():
            raise HTTPException(404)
        return FileResponse(p)
