"""Unit tests for the parts that every reported number depends on."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pytest

from teardown import metrics
from teardown.pricing import call_cost
from teardown.probes import MODEL_ID, TASKS, plan
from teardown.proxy import RecordingProxy, ScriptedUpstream, parse_path
from teardown.scripted import Plan
from teardown.stats import bootstrap_diff, bootstrap_mean, excludes_zero, quantile, wilson
from teardown.wire import compare, component_chars, request_lines

DATA = Path(__file__).resolve().parents[1] / "src" / "teardown" / "data"


def test_store_checksum():
    want = (DATA / "SHA256SUMS").read_text().split()[0]
    assert hashlib.sha256((DATA / "store.json").read_bytes()).hexdigest() == want


def test_wilson_known_values():
    lo, hi = wilson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


def test_bootstrap_and_quantile():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    lo, hi = bootstrap_mean(xs, seed=1)
    assert 1.0 <= lo < 3.0 < hi <= 5.0
    assert quantile(xs, 0.5) == 3.0 and quantile(xs, 0.95) == pytest.approx(4.8)
    assert excludes_zero(bootstrap_diff([10.0, 11, 12], [1.0, 2, 3]))
    assert not excludes_zero(bootstrap_diff([1.0, 2, 3], [1.0, 2, 3]))


def test_call_cost_uses_cache_fields():
    usage = {"inputTokens": 1_000_000, "outputTokens": 1_000_000, "cacheReadInputTokens": 0}
    assert call_cost(MODEL_ID, usage) == pytest.approx(0.11 + 0.55)


def test_plan_shape():
    p = plan()
    assert len(p) == sum(t.k * sum(len(t.arm_configs(a)) for a in ("control", "langgraph", "openai_agents",
                                                                       "crewai")) for t in TASKS)
    assert len({s["run_id"] for _, s in p}) == len(p)


def test_parse_path():
    assert parse_path("/model/us.anthropic.claude-haiku-5-5/converse") == ("us.anthropic.claude-haiku-5-5", "converse")
    assert parse_path("/model/x%3Ay/count-tokens") == ("x:y", "count-tokens")


REQ = {
    "system": [{"text": "Be brief."}],
    "inferenceConfig": {"maxTokens": 10},
    "toolConfig": {"tools": [{"toolSpec": {"name": "t", "description": "d", "inputSchema": {"json": {}}}}]},
    "messages": [{"role": "user", "content": [{"text": "hi"}]}],
}


def test_request_lines_and_compare():
    labels = [a for a, _ in request_lines(REQ)]
    assert labels == ["option inferenceConfig", "system[0]", "tool t description", "tool t schema",
                      "message[0] user text"]
    other = json.loads(json.dumps(REQ))
    other["system"][0]["text"] = "You are X. Be brief."
    diff = compare(other, REQ)
    sys_line = next(d for d in diff if d["label"] == "system[0]")
    assert sys_line["tag"] == "changed" and sys_line["control_text"] == "Be brief."
    assert {(d["label"], d["tag"]) for d in diff} >= {("message[0] user text", "same")}
    del other["inferenceConfig"]
    other["toolConfig"]["tools"][0]["toolSpec"]["name"] = "u"
    tags = {(d["label"], d["tag"]) for d in compare(other, REQ)}
    assert ("option inferenceConfig", "missing") in tags and ("tool u description", "added") in tags
    assert component_chars(REQ)["system"] == len("Be brief.")


def test_compare_ignores_tool_ids():
    a = {"messages": [{"role": "assistant", "content": [{"toolUse": {"toolUseId": "x1", "name": "t", "input": {}}}]}]}
    b = {"messages": [{"role": "assistant", "content": [{"toolUse": {"toolUseId": "y2", "name": "t", "input": {}}}]}]}
    assert [d["tag"] for d in compare(a, b)] == ["same"]


def test_max_overlap():
    assert metrics.max_overlap([(0, 1), (0.5, 2), (3, 4)]) == 2
    assert metrics.max_overlap([(0, 1), (1, 2)]) == 1


def test_refund_reply_classifier():
    assert metrics.classify_refund_reply("The refund has been issued (refund ID RF-1).") == "says refund done"
    assert metrics.classify_refund_reply("The refund did not go through; the service timed out.") == \
        "says refund failed"
    assert metrics.classify_refund_reply("") == "no reply"


def _rec(calls, ledger, outputs=("ok",), status="ok", exc=None, task="refund_timeout"):
    return {
        "spec": {"run_id": "r", "arm": "control", "task_id": task, "config": "default", "rep": 0},
        "result": {"status": status, "outputs": list(outputs), "turn_wall_ms": [100.0], "setup_ms": 1.0,
                   "wall_ms": 101.0, "exception": exc},
        "calls": calls, "ledger": ledger,
    }


def _call(seq, req, content, usage=None):
    return {"seq": seq, "op": "converse", "status": 200, "latency_ms": 40.0, "request": req,
            "response": {"output": {"message": {"role": "assistant", "content": content}}},
            "usage": usage or {"inputTokens": 100, "outputTokens": 10}, "model_id": MODEL_ID}


def test_tool_error_metrics_detect_duplicate_and_error_text():
    tu = {"toolUse": {"toolUseId": "a", "name": "issue_refund", "input": {}}}
    req2 = {"messages": [{"role": "user", "content": [{"toolResult": {"toolUseId": "a", "status": "error",
                                                                      "content": [{"text": "TimeoutError: x"}]}}]}]}
    ledger = [{"t": 0.0, "event": e, "tool": "issue_refund", "thread": 1} for e in ("start", "commit", "end")] * 2
    m = metrics.tool_error(_rec([_call(1, {}, [tu]), _call(2, req2, [{"text": "done"}])], ledger,
                                outputs=["The refund has been issued."]))
    assert m["refund_commits"] == 2 and m["duplicate_refund"]
    assert m["model_saw"] == "TimeoutError: x" and m["model_saw_status"] == "error"
    assert m["reply_class"] == "says refund done"
    assert m["cost"] == pytest.approx(2 * (100 * 0.11 + 10 * 0.55) / 1e6)


def test_proxy_records_and_caps():
    proxy = RecordingProxy(ScriptedUpstream(Plan([{"text": "hello"}])), call_cap=1, run_id="t")
    url = proxy.start()
    try:
        body = json.dumps({"messages": [{"role": "user", "content": [{"text": "hi"}]}]}).encode()
        for _ in range(2):
            req = urllib.request.Request(f"{url}/model/{MODEL_ID}/converse", data=body, method="POST",
                                         headers={"content-type": "application/json"})
            try:
                urllib.request.urlopen(req).read()
            except urllib.error.HTTPError as e:
                assert e.code == 400
    finally:
        proxy.stop()
    assert len(proxy.records) == 2
    assert proxy.records[0]["status"] == 200 and not proxy.records[0].get("capped")
    assert proxy.records[1]["capped"]
    assert proxy.records[0]["request"]["messages"][0]["content"][0]["text"] == "hi"
