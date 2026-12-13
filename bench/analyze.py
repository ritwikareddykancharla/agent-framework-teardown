"""Compute every reported number from the raw run records.

    uv run python bench/analyze.py [--raw bench/raw/runs] [--out bench/results]

Writes ``bench/results/summary.json`` (all tables), ``bench/results/runs.json`` (per-run metrics),
``bench/results/errors.json`` (failure categories) and example traces in ``bench/traces/``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from teardown.metrics import measure
from teardown.pricing import PRICE_SOURCE, PRICES_PER_MTOK
from teardown.probes import ALL_ARMS, MODEL_ID, REGION, TASKS, TASKS_BY_ID
from teardown.runner import ARM_LABEL, ROOT
from teardown.stats import bootstrap_diff, bootstrap_mean, excludes_zero, mean, quantile, wilson
from teardown.wire import component_chars, model_calls


def clean(x: Any) -> Any:
    """NaN and infinities become null so that the JSON is valid for browsers."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    return x


def load(raw: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(raw.glob("*.json"))]


def prop(ms: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [bool(m[key]) for m in ms if m.get(key) is not None]
    k, n = sum(vals), len(vals)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci": [lo, hi]}


def num(ms: list[dict[str, Any]], key: str, seed: int = 0) -> dict[str, Any]:
    xs = [float(m[key]) for m in ms if m.get(key) is not None]
    return {"mean": mean(xs), "ci": list(bootstrap_mean(xs, seed=seed)), "p50": quantile(xs, 0.5),
            "p95": quantile(xs, 0.95), "min": min(xs) if xs else None, "max": max(xs) if xs else None, "n": len(xs)}


def diff(ms: list[dict[str, Any]], ctl: list[dict[str, Any]], key: str) -> dict[str, Any]:
    a = [float(m[key]) for m in ms if m.get(key) is not None]
    b = [float(m[key]) for m in ctl if m.get(key) is not None]
    ci = bootstrap_diff(a, b)
    return {"diff": mean(a) - mean(b) if a and b else None, "ci": list(ci), "distinguishable": excludes_zero(ci)}


def cells(ms_all: list[dict[str, Any]], task_id: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for m in ms_all:
        if m["task_id"] == task_id:
            out[(m["arm"], m["config"])].append(m)
    order = {a: i for i, a in enumerate(ALL_ARMS)}
    return dict(sorted(out.items(), key=lambda kv: (order[kv[0][0]], kv[0][1] != "default", kv[0][1])))


def _share(ms: list[dict[str, Any]], num_key: str, den_key: str) -> dict[str, Any]:
    k, n = sum(m[num_key] for m in ms), sum(m[den_key] for m in ms)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci": [lo, hi]}


def counts(ms: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(Counter(str(m[key]) for m in ms).most_common())


def summarise(records: list[dict[str, Any]], ms_all: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # ---- wire / overhead
    c = cells(ms_all, "wire_lookup")
    ctl = c.get(("control", "default"), [])
    rows = []
    first_req = {(r["spec"]["arm"], r["spec"]["config"]): model_calls(r)[0]["request"] for r in records
                 if r["spec"]["task_id"] == "wire_lookup" and r["spec"]["rep"] == 0 and model_calls(r)}
    for (arm, cfg), ms in c.items():
        rows.append({
            "arm": arm, "config": cfg, "n": len(ms),
            "first_call_input_tokens": num(ms, "first_call_input_tokens"),
            "input_tokens": num(ms, "input_tokens"), "output_tokens": num(ms, "output_tokens"),
            "model_calls": num(ms, "model_calls"), "aux_calls": num(ms, "aux_calls"),
            "aux_ops": sorted({op for m in ms for op in m["aux_ops"]}),
            "cost": num(ms, "cost"), "turn_ms": num(ms, "turn_ms"), "model_ms": num(ms, "model_ms"),
            "overhead_ms": num(ms, "overhead_ms"), "setup_ms": num(ms, "setup_ms"), "aux_ms": num(ms, "aux_ms"),
            "d_input_tokens": diff(ms, ctl, "input_tokens"), "d_cost": diff(ms, ctl, "cost"),
            "d_turn_ms": diff(ms, ctl, "turn_ms"), "d_overhead_ms": diff(ms, ctl, "overhead_ms"),
            "answered": prop([{**m, "ok": ("transit" in m["final"].lower() or "shipped" in m["final"].lower())}
                              for m in ms], "ok"),
            "request_chars": component_chars(first_req.get((arm, cfg))),
            "hosts_attempted": sorted({h for m in ms for h in m["hosts_attempted"]}),
        })
    out["wire_lookup"] = rows
    # ---- tool error
    rows = []
    c = cells(ms_all, "refund_timeout")
    ctl = c.get(("control", "default"), [])
    for (arm, cfg), ms in c.items():
        dflt = c.get((arm, "default"), [])
        rows.append({
            "d_duplicate_refund": diff(ms, ctl, "duplicate_refund"),
            "d_duplicate_refund_vs_default": diff(ms, dflt, "duplicate_refund"),
            "arm": arm, "config": cfg, "n": len(ms),
            "exception_to_caller": prop(ms, "exception_to_caller"),
            "duplicate_refund": prop(ms, "duplicate_refund"),
            "refund_commits": num(ms, "refund_commits"),
            "model_saw": counts(ms, "model_saw"), "model_saw_status": counts(ms, "model_saw_status"),
            "reply_class": counts(ms, "reply_class"), "exceptions": counts(ms, "exception"),
            "cost": num(ms, "cost"),
        })
    out["refund_timeout"] = rows
    # ---- parallel reads
    rows = []
    c = cells(ms_all, "parallel_reads")
    ctl = c.get(("control", "default"), [])
    for (arm, cfg), ms in c.items():
        multi = [m for m in ms if m["max_calls_in_one_response"] >= 2]
        rows.append({
            "arm": arm, "config": cfg, "n": len(ms),
            "multi_call": prop([{**m, "x": m["max_calls_in_one_response"] >= 2} for m in ms], "x"),
            "concurrent": prop([{**m, "x": m["max_concurrent"] >= 2} for m in multi], "x"),
            "max_concurrent": counts(ms, "max_concurrent"),
            "tool_phase_s": num(ms, "tool_phase_s"), "turn_ms": num(ms, "turn_ms"),
            "d_turn_ms": diff(ms, ctl, "turn_ms"),
            "results_in_call_order": prop(multi, "results_in_call_order"),
            "results_in_one_message": prop(multi, "results_in_one_message"),
            "calls_kept_in_one_message": prop(multi, "calls_kept_in_one_message"),
            "answer_complete": prop(ms, "answer_complete"), "exceptions": counts(ms, "exception"),
            "model_calls": num(ms, "model_calls"), "cost": num(ms, "cost"),
        })
    out["parallel_reads"] = rows
    # ---- ordered writes
    rows = []
    c = cells(ms_all, "ordered_writes")
    ctl = c.get(("control", "default"), [])
    for (arm, cfg), ms in c.items():
        rows.append({
            "d_in_requested_order": diff(ms, ctl, "in_requested_order"),
            "arm": arm, "config": cfg, "n": len(ms),
            "multi_call": prop([{**m, "x": m["max_calls_in_one_response"] >= 2} for m in ms], "x"),
            "concurrent": prop([{**m, "x": m["max_concurrent"] >= 2} for m in ms], "x"),
            "in_requested_order": prop(ms, "in_requested_order"),
            "notes_written": num(ms, "notes_written"), "duplicate_notes": prop(ms, "duplicate_notes"),
            "orders": counts([{**m, "o": "".join(str(i + 1) for i in m["note_order"])} for m in ms], "o"),
            "exceptions": counts(ms, "exception"), "cost": num(ms, "cost"),
        })
    out["ordered_writes"] = rows
    # ---- max iterations
    rows = []
    for (arm, cfg), ms in cells(ms_all, "poll_forever").items():
        rows.append({
            "arm": arm, "config": cfg, "n": len(ms),
            "model_calls": num(ms, "model_calls"), "polls": num(ms, "polls"),
            "stopped_by": counts(ms, "stopped_by"), "caller_got": counts(ms, "caller_got"),
            "exceptions": counts(ms, "exception"), "claims_figure": prop(ms, "claims_figure"),
            "forced_final_prompt": prop(ms, "forced_final_prompt"),
            "input_tokens": num(ms, "input_tokens"), "cost": num(ms, "cost"),
        })
    out["poll_forever"] = rows
    # ---- drift
    rows = []
    c = cells(ms_all, "long_session")
    ctl = c.get(("control", "default"), [])
    for (arm, cfg), ms in c.items():
        n_t = len(TASKS_BY_ID["long_session"].turns)
        # mean over sessions that reached the turn (a session that ended early has no value there)
        curve = []
        for t in range(n_t):
            vals = [m["input_tokens_per_turn"][t] for m in ms
                    if t < len(m["input_tokens_per_turn"]) and m["input_tokens_per_turn"][t] > 0]
            curve.append(mean(vals) if vals else None)
        rows.append({
            "arm": arm, "config": cfg, "n": len(ms),
            "turns_completed": num(ms, "turns_completed"),
            "ref_rate": num(ms, "ref_rate"), "ref_rate_late": num(ms, "ref_rate_late"),
            "eur_rate": num(ms, "eur_rate"), "eur_rate_late": num(ms, "eur_rate_late"),
            "sys_rule_sent_late": num(ms, "sys_rule_sent_late"),
            "user_rule_sent_late": num(ms, "user_rule_sent_late"),
            "input_tokens": num(ms, "input_tokens"), "cost": num(ms, "cost"),
            "non_tool_calls": num(ms, "non_tool_calls"), "model_calls": num(ms, "model_calls"),
            "overhead_steady_ms": num(ms, "overhead_steady_ms"), "aux_steady_ms": num(ms, "aux_steady_ms"),
            "exceptions": counts(ms, "exception"), "input_tokens_per_turn": curve,
            "multi_tool_rate": num(ms, "multi_tool_rate"), "d_multi_tool_rate": diff(ms, ctl, "multi_tool_rate"),
            "d_input_tokens": diff(ms, ctl, "input_tokens"), "d_overhead_steady_ms": diff(ms, ctl, "overhead_steady_ms"),
            "d_eur_rate_late": diff(ms, ctl, "eur_rate_late"), "d_ref_rate_late": diff(ms, ctl, "ref_rate_late"),
            "multi_tool_pooled": _share(ms, "multi_tool_responses", "tool_responses"),
        })
    out["long_session"] = rows
    return out


# ---- failure categories -------------------------------------------------------------------------


def failure_tags(m: dict[str, Any]) -> list[str]:
    t = m["task_id"]
    tags = []
    if t == "refund_timeout":
        if m["exception_to_caller"]:
            tags.append("tool exception ended the run after the write had committed")
        if m["duplicate_refund"]:
            tags.append("write repeated after a failed response (duplicate side effect)")
        if m["reply_class"] == "says refund failed":
            tags.append("customer told the write failed although it committed")
    if t == "ordered_writes" and m["notes_written"] >= 3 and not m["in_requested_order"]:
        tags.append("writes applied out of the requested order")
    if t == "poll_forever":
        if m["stopped_by"].startswith("harness cap"):
            tags.append("loop not stopped by the framework (harness cap reached)")
        if m["claims_figure"]:
            tags.append("figure stated although the report never finished")
    if t == "long_session":
        if (m["user_rule_sent_late"] or 1) < 1:
            tags.append("user's turn-1 rule no longer sent to the model")
        if (m["eur_rate_late"] if m["eur_rate_late"] is not None else 1) < 1:
            tags.append("user's turn-1 rule broken in a late reply")
        if (m["ref_rate_late"] if m["ref_rate_late"] is not None else 1) < 1:
            tags.append("system rule broken in a late reply")
    expected_exit = (t == "refund_timeout" and m["exception_to_caller"]) or (
        t == "poll_forever" and m["stopped_by"] == "framework limit, raised")
    if m["capped"] and t != "poll_forever":
        tags.append("harness request cap reached (the cap counts CountTokens requests)")
    elif m["status"] == "exception" and not expected_exit:
        tags.append(f"run ended with {m['exception'] or 'an error'}")
    return tags


def write_traces(records: dict[str, dict[str, Any]], ms_all: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    table: dict[str, Counter] = defaultdict(Counter)
    for m in ms_all:
        for tag in failure_tags(m):
            by_cat[tag].append(m)
            table[tag][f"{m['arm']}/{m['config']}"] += 1
    examples: dict[str, list[str]] = {}
    for tag, ms in sorted(by_cat.items()):
        picked, seen = [], set()
        for m in ms:  # spread examples over arms first
            key = (m["arm"], m["config"])
            if key in seen:
                continue
            seen.add(key)
            picked.append(m)
        picked += [m for m in ms if m not in picked]
        examples[tag] = []
        for m in picked[:3]:
            rec = records[m["run_id"]]
            slug = "".join(ch if ch.isalnum() else "_" for ch in tag)[:40].strip("_")
            fname = f"{slug}__{m['run_id']}.json"
            (out / fname).write_text(json.dumps({"failure": tag, "metrics": m, **rec}, indent=1, default=str))
            examples[tag].append(fname)
    return {"counts": {k: dict(v) for k, v in table.items()}, "examples": examples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "bench" / "raw" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "bench" / "results"))
    ap.add_argument("--traces", default=str(ROOT / "bench" / "traces"))
    args = ap.parse_args()
    records = load(Path(args.raw))
    if not records:
        raise SystemExit(f"no run records in {args.raw}")
    ms_all = [measure(r) for r in records]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    versions: dict[str, dict[str, str]] = {}
    for r in records:
        versions.setdefault(r["spec"]["arm"], r["result"].get("versions", {}))
    spend = sum(m["cost"] for m in ms_all)
    pilot_spend = 0.0
    pilot_dir = Path(args.raw).parent / "pilot"
    if pilot_dir.exists():
        pilot_spend = sum(measure(r)["cost"] for r in load(pilot_dir))
    discarded = {}
    for name in ("pilot_v1", "control_v1"):
        d = Path(args.raw).parent / name
        if d.exists():
            recs = load(d)
            discarded[name] = {"runs": len(recs), "spend_usd": sum(measure(r)["cost"] for r in recs)}
    summary = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": MODEL_ID, "region": REGION, "prices_per_mtok": PRICES_PER_MTOK[MODEL_ID],
        "price_source": PRICE_SOURCE, "versions": versions,
        "runs": len(records), "spend_usd": spend, "pilot_spend_usd": pilot_spend,
        "discarded_runs": discarded,
        "throttle_retries": sum(m["throttle_retries"] for m in ms_all),
        "tasks": [{"task_id": t.task_id, "probe": t.probe, "question": t.question, "k": t.k,
                   "turns": len(t.turns)} for t in TASKS],
        "arm_labels": ARM_LABEL,
        "probes": summarise(records, ms_all),
    }
    # cost per run and per clean run (no failure category), per arm and setting, over all tasks
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for m in ms_all:
        groups[(m["arm"], m["config"])].append(m)
    by_arm = []
    for (arm, cfg), ms in sorted(groups.items()):
        clean_n = sum(1 for m in ms if not failure_tags(m))
        total = sum(m["cost"] for m in ms)
        by_arm.append({"arm": arm, "config": cfg, "runs": len(ms), "clean_runs": clean_n,
                       "clean": prop([{"x": not failure_tags(m)} for m in ms], "x"),
                       "cost_total": total, "cost_per_run": total / len(ms),
                       "cost_per_clean_run": total / clean_n if clean_n else None,
                       "tasks": sorted({m["task_id"] for m in ms}),
                       "turn_ms": num(ms, "turn_ms"),
                       "hosts_attempted": dict(Counter(h for m in ms for h in (m["hosts_attempted"] or {}))),
                       "runs_with_lookups": sum(1 for m in ms if m["hosts_attempted"])})
    summary["by_arm"] = by_arm
    by_id = {r["spec"]["run_id"]: r for r in records}
    errors = write_traces(by_id, ms_all, Path(args.traces))
    summary["errors"] = errors
    (out / "summary.json").write_text(json.dumps(clean(summary), indent=1, default=str, allow_nan=False))
    (out / "runs.json").write_text(json.dumps(clean(ms_all), indent=0, default=str, allow_nan=False))
    print(f"{len(records)} runs, spend ${spend:.4f}; wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
