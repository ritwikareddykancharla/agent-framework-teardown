"""Copy the results into ``ui/data/`` and build the side-by-side wire view data.

    uv run python bench/build_ui_data.py

``ui/data/summary.json``  : bench/results/summary.json as is
``ui/data/wire.json``     : for each task, repeat 0 of every arm and configuration: each model call's
                            request as labelled lines grouped by section, each line tagged against
                            the control arm's request at the same call position, and the response.
``ui/data/control_first_requests.json`` : the control's first request per task (used by the API).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

from teardown.metrics import _turn_of
from teardown.probes import ALL_ARMS, TASKS
from teardown.runner import ARM_LABEL, ROOT
from teardown.wire import compare, model_calls, response_text, response_tool_uses

RAW = ROOT / "bench" / "raw" / "runs"
OUT = ROOT / "ui" / "data"
MAX_TEXT = 900
MAX_CALLS = 12
SECTIONS = (("option", "options"), ("toolConfig", "tools"), ("tool ", "tools"), ("system", "system"),
            ("message", "messages"))


def section(label: str) -> str:
    for prefix, name in SECTIONS:
        if label.startswith(prefix):
            return name
    return "options"


def clip(s: str) -> str:
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT] + f" [... {len(s) - MAX_TEXT} more characters]"


def pick_calls(task_id: str, calls: list[dict[str, Any]]) -> list[int]:
    if task_id != "long_session":
        return list(range(min(len(calls), MAX_CALLS)))
    # first model call of turns 1, 6, 11, 16 and 20
    firsts: dict[int, int] = {}
    for i, c in enumerate(calls):
        firsts.setdefault(_turn_of(c.get("request")), i)
    return [firsts[t] for t in (0, 5, 10, 15, 19) if t in firsts]


def call_view(rec: dict[str, Any], idx: int, ctl_req: dict[str, Any] | None) -> dict[str, Any]:
    calls = model_calls(rec)
    c = calls[idx]
    seq_prev = calls[idx - 1]["seq"] if idx else -1
    aux = [a["op"] for a in rec["calls"] if seq_prev < a["seq"] < c["seq"] and a["op"] not in ("converse",
                                                                                                "converse-stream")]
    lines: dict[str, list[dict[str, str]]] = {"options": [], "system": [], "tools": [], "messages": []}
    missing: list[dict[str, str]] = []
    for d in compare(c.get("request"), ctl_req) if rec["spec"]["arm"] != "control" else [
            {"label": a, "text": b, "tag": "same"} for a, b in _lines(c.get("request"))]:
        item = {"label": d["label"], "text": clip(d["text"]), "tag": d["tag"]}
        if "control_text" in d:
            item["control_text"] = clip(d["control_text"])
        (missing if d["tag"] == "missing" else lines[section(d["label"])]).append(item)
    return {
        "index": idx, "seq": c["seq"], "status": c.get("status"), "capped": bool(c.get("capped")),
        "latency_ms": c.get("latency_ms"), "usage": c.get("usage"), "aux_before": aux,
        "turn": _turn_of(c.get("request")),
        "sections": lines, "missing": missing,
        "response": {"text": clip(response_text(c)), "tools": [{"name": t["name"], "input": t.get("input")}
                                                               for t in response_tool_uses(c)]},
    }


def _lines(req: dict[str, Any] | None) -> list[tuple[str, str]]:
    from teardown.wire import request_lines

    return request_lines(req)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--summary", default=str(ROOT / "bench" / "results" / "summary.json"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.summary, OUT / "summary.json")
    recs = {p.stem: json.loads(p.read_text()) for p in Path(args.raw).glob("*__r0.json")}
    wire: dict[str, Any] = {}
    ctl_first: dict[str, Any] = {}
    for task in TASKS:
        ctl = recs.get(f"{task.task_id}__control__default__r0")
        ctl_calls = model_calls(ctl) if ctl else []
        if ctl_calls:
            ctl_first[task.task_id] = ctl_calls[0]["request"]
        cells = []
        for arm in ALL_ARMS:
            for cfg in task.arm_configs(arm):
                rec = recs.get(f"{task.task_id}__{arm}__{cfg}__r0")
                if not rec:
                    continue
                calls = model_calls(rec)
                views = []
                for i in pick_calls(task.task_id, calls):
                    # long session: compare with the control's call for the same turn
                    if task.task_id == "long_session":
                        t = _turn_of(calls[i].get("request"))
                        j = next((k for k, cc in enumerate(ctl_calls) if _turn_of(cc.get("request")) == t), None)
                    else:
                        j = i if i < len(ctl_calls) else None
                    views.append(call_view(rec, i, ctl_calls[j]["request"] if j is not None else None))
                res = rec["result"]
                cells.append({
                    "arm": arm, "config": cfg, "label": ARM_LABEL[arm], "run_id": rec["spec"]["run_id"],
                    "versions": res.get("versions", {}), "status": res.get("status"),
                    "exception": (res.get("exception") or {}).get("type"),
                    "exception_message": ((res.get("exception") or {}).get("message") or "")[:400],
                    "final": clip((res.get("outputs") or [""])[-1] if res.get("outputs") else ""),
                    "n_model_calls": len(calls), "n_aux_calls": len(rec["calls"]) - len(calls),
                    "ledger": [{k: e[k] for k in ("event", "tool") if k in e} | ({"text": e["text"]} if "text" in e
                                                                                  else {})
                               for e in rec["ledger"] if e["event"] in ("commit", "start")][:40],
                    "calls": views,
                })
        wire[task.task_id] = {"question": task.question, "turns": task.turns if len(task.turns) < 3 else
                              task.turns[:1] + [f"... {len(task.turns) - 1} more turns"], "cells": cells}
    (OUT / "wire.json").write_text(json.dumps(wire, separators=(",", ":"), default=str))
    (OUT / "control_first_requests.json").write_text(json.dumps(ctl_first))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from findings import build as build_findings

    summary = json.loads(Path(args.summary).read_text())
    (OUT / "findings.json").write_text(json.dumps(
        [{k: f[k] for k in ("id", "title", "framework", "version", "kind", "html", "repro")}
         for f in build_findings(summary)], indent=1))
    print(f"wrote {OUT / 'wire.json'} ({(OUT / 'wire.json').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
