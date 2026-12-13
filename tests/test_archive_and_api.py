from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("archive", ROOT / "bench" / "archive.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


def test_archive_round_trip():
    base = {"system": [{"text": "s"}], "toolConfig": {"tools": []}}
    m1 = [{"role": "user", "content": [{"text": "a"}]}]
    m2 = m1 + [{"role": "assistant", "content": [{"text": "b"}]}, {"role": "user", "content": [{"text": "c"}]}]
    m3 = [{"role": "user", "content": [{"text": "summary"}]}]  # rewritten history: stored in full
    rec = {"spec": {"run_id": "x"}, "calls": [
        {"op": "converse", "request": {**base, "messages": m1}},
        {"op": "count-tokens", "request": {"input": {}}},
        {"op": "converse", "request": {**base, "messages": m2}},
        {"op": "converse", "request": {**base, "messages": m3}},
    ]}
    enc = archive._encode(rec)
    assert "_delta_prefix" in enc["calls"][2]["request"]
    assert "_delta_prefix" not in enc["calls"][3]["request"]
    assert archive._decode(json.loads(json.dumps(enc))) == rec


def test_api_tasks_and_scripted_run():
    from teardown.api import app
    from teardown.runner import arm_available

    client = TestClient(app)
    tasks = client.get("/api/tasks").json()
    assert {t["task_id"] for t in tasks} >= {"wire_lookup", "refund_timeout", "long_session"}
    assert client.post("/api/run", json={"task_id": "nope", "arm": "control"}).status_code == 404
    assert client.post("/api/run", json={"task_id": "wire_lookup", "arm": "control",
                                         "model": "bedrock"}).status_code == 403
    if not arm_available("control"):
        return
    r = client.post("/api/run", json={"task_id": "refund_timeout", "arm": "control"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "scripted"
    assert body["metrics"]["model_saw"].startswith("TimeoutError")
    assert body["calls"][0]["lines"][0]["label"].startswith("option")
