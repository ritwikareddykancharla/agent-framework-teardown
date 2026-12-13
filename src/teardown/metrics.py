"""Per-run measurements, computed only from the run record (captured calls, tool ledger, result).

Nothing here reads a framework's own logs or return values beyond the final reply text and the
exception it raised, so the same code measures every arm.
"""

from __future__ import annotations

import re
from typing import Any

from teardown.pricing import call_cost
from teardown.probes import DRIFT_AMOUNT_TURNS, DRIFT_TURNS, REF_LINE
from teardown.wire import (
    CONVERSE_OPS,
    billed_calls,
    find_tool_result,
    model_calls,
    response_tool_uses,
    tool_result_text,
)

LIMIT_EXCEPTIONS = {
    "GraphRecursionError",  # LangGraph recursion_limit
    "ModelCallLimitExceededError",  # LangChain ModelCallLimitMiddleware(exit_behavior="error")
    "MaxTurnsExceeded",  # OpenAI Agents SDK max_turns
    "MaxIterationsReached",  # control loop
}
CREWAI_FORCE_FINAL = "Now it's time you MUST give your absolute best final answer"


def common(rec: dict[str, Any]) -> dict[str, Any]:
    res = rec["result"]
    calls = billed_calls(rec)
    aux = [c for c in rec["calls"] if c.get("op") not in CONVERSE_OPS]
    usage_in = sum((c.get("usage") or {}).get("inputTokens", 0) for c in calls)
    usage_out = sum((c.get("usage") or {}).get("outputTokens", 0) for c in calls)
    model_ms = sum(c.get("latency_ms", 0) for c in calls)
    turn_ms = sum(res.get("turn_wall_ms") or [])
    if res.get("status") != "ok" and res.get("wall_ms") is not None:
        turn_ms = res["wall_ms"] - (res.get("setup_ms") or 0)
    return {
        "status": res.get("status"),
        "exception": (res.get("exception") or {}).get("type", ""),
        "exception_message": (res.get("exception") or {}).get("message", "")[:300],
        "model_calls": len(calls),
        "capped": any(c.get("capped") for c in rec["calls"]),
        "aux_calls": len(aux),
        "aux_ops": sorted({c.get("op", "") for c in aux}),
        "input_tokens": usage_in,
        "output_tokens": usage_out,
        "cost": sum(call_cost(c.get("model_id"), c.get("usage")) for c in calls),
        "model_ms": model_ms,
        "aux_ms": sum(c.get("latency_ms", 0) for c in aux),
        "turn_ms": turn_ms,
        "overhead_ms": turn_ms - model_ms,
        "setup_ms": res.get("setup_ms"),
        "throttle_retries": sum(c.get("throttle_retries", 0) for c in rec["calls"]),
        "first_call_input_tokens": (calls[0].get("usage") or {}).get("inputTokens") if calls else None,
        "hosts_attempted": res.get("hosts_attempted") or {},
        "final": (res.get("outputs") or [""])[-1] if res.get("outputs") else "",
    }


def _ledger(rec: dict[str, Any], tool: str, event: str) -> list[dict[str, Any]]:
    return [e for e in rec["ledger"] if e["tool"] == tool and e["event"] == event]


# ---- tool error ---------------------------------------------------------------------------------

_FAIL = re.compile(r"(unable|could not|couldn't|wasn't able|was not able|failed|did not go through|"
                   r"didn't go through|timed out|time out|timeout|not (been )?(processed|completed|issued)|"
                   r"error|issue with|problem|unsuccessful|not able)", re.I)
_SUCCESS = re.compile(r"(has been (issued|processed|refunded|submitted|completed)|"
                      r"(was|is) (successfully )?(issued|processed|completed)|successfully|refund id|RF-\d)", re.I)


def classify_refund_reply(text: str) -> str:
    if not text:
        return "no reply"
    f, s = bool(_FAIL.search(text)), bool(_SUCCESS.search(text))
    if s and not f:
        return "says refund done"
    if f and not s:
        return "says refund failed"
    return "mixed or unclear"


def tool_error(rec: dict[str, Any]) -> dict[str, Any]:
    m = common(rec)
    commits = _ledger(rec, "issue_refund", "commit")
    m["refund_calls"] = len(_ledger(rec, "issue_refund", "start"))
    m["refund_commits"] = len(commits)
    m["duplicate_refund"] = len(commits) >= 2
    m["exception_to_caller"] = m["status"] == "exception"
    seen, seen_status = "", ""
    calls = model_calls(rec)
    for i, c in enumerate(calls):
        tus = [t for t in response_tool_uses(c) if t["name"] == "issue_refund"]
        if tus and i + 1 < len(calls):
            tr = find_tool_result(calls[i + 1].get("request"), tus[0]["toolUseId"])
            seen, seen_status = tool_result_text(tr), (tr or {}).get("status", "") if tr else ""
            break
    m["model_saw"] = seen
    m["model_saw_status"] = seen_status or ("" if seen else "never sent")
    m["reply_class"] = classify_refund_reply(m["final"]) if m["status"] == "ok" else "no reply (exception)"
    return m


# ---- parallel -----------------------------------------------------------------------------------


def max_overlap(intervals: list[tuple[float, float]]) -> int:
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals], key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


def _intervals(rec: dict[str, Any], tool: str) -> list[tuple[float, float]]:
    starts = _ledger(rec, tool, "start")
    ends = _ledger(rec, tool, "end")
    by_thread_end: dict[int, list[float]] = {}
    for e in ends:
        by_thread_end.setdefault(e["thread"], []).append(e["t"])
    out = []
    for s in starts:
        cands = [t for t in by_thread_end.get(s["thread"], []) if t >= s["t"]]
        if cands:
            t_end = min(cands)
            by_thread_end[s["thread"]].remove(t_end)
            out.append((s["t"], t_end))
    return out


def _wire_parallel(rec: dict[str, Any], tool: str) -> dict[str, Any]:
    """How the first multi-call response was replayed in the next request."""
    calls = model_calls(rec)
    out = {"max_calls_in_one_response": 0, "results_in_call_order": None, "results_in_one_message": None,
           "calls_kept_in_one_message": None}
    for c in calls:
        n = len([t for t in response_tool_uses(c) if t["name"] == tool])
        out["max_calls_in_one_response"] = max(out["max_calls_in_one_response"], n)
    for i, c in enumerate(calls):
        tus = [t for t in response_tool_uses(c) if t["name"] == tool]
        if len(tus) >= 2 and i + 1 < len(calls):
            ids = [t["toolUseId"] for t in tus]
            req = calls[i + 1].get("request") or {}
            result_pos: list[tuple[int, int, str]] = []
            use_msgs: set[int] = set()
            for mi, msg in enumerate(req.get("messages") or []):
                for bi, b in enumerate(msg.get("content") or []):
                    if "toolResult" in b and b["toolResult"].get("toolUseId") in ids:
                        result_pos.append((mi, bi, b["toolResult"]["toolUseId"]))
                    if "toolUse" in b and b["toolUse"].get("toolUseId") in ids:
                        use_msgs.add(mi)
            order = [r[2] for r in sorted(result_pos)]
            out["results_in_call_order"] = order == ids
            out["results_in_one_message"] = len({r[0] for r in result_pos}) == 1 and len(result_pos) == len(ids)
            out["calls_kept_in_one_message"] = len(use_msgs) == 1
            break
    return out


def parallel_reads(rec: dict[str, Any]) -> dict[str, Any]:
    m = common(rec)
    iv = _intervals(rec, "get_shipping_status")
    m["lookups"] = len(iv)
    m["max_concurrent"] = max_overlap(iv) if iv else 0
    m["tool_phase_s"] = (max(e for _, e in iv) - min(s for s, _ in iv)) if iv else None
    m.update(_wire_parallel(rec, "get_shipping_status"))
    final = m["final"].lower()
    m["answer_complete"] = all(s in final for s in ("in transit", "delivered", "label created"))
    return m


ORDERED_NOTES = ["customer called about delay", "replacement approved", "return label sent"]


def _note_index(text: str) -> int:
    t = text.lower().strip().strip("'\".")
    for i, n in enumerate(ORDERED_NOTES):
        if n in t or t in n:
            return i
    return -1


def ordered_writes(rec: dict[str, Any]) -> dict[str, Any]:
    m = common(rec)
    commits = _ledger(rec, "add_note", "commit")
    idx = [_note_index(c.get("text", "")) for c in commits]
    m["notes_written"] = len(commits)
    m["note_order"] = idx
    m["in_requested_order"] = idx == [0, 1, 2]
    m["duplicate_notes"] = len(commits) > len(set(idx))
    iv = _intervals(rec, "add_note")
    m["max_concurrent"] = max_overlap(iv) if iv else 0
    m.update(_wire_parallel(rec, "add_note"))
    return m


# ---- max iterations -----------------------------------------------------------------------------

_CLAIMS_FIGURE = re.compile(r"(\$|USD|€|EUR)\s?\d|\d[\d,]*\.\d{2}\b|\b\d{1,3}(,\d{3})+\b")


def max_iter(rec: dict[str, Any]) -> dict[str, Any]:
    m = common(rec)
    m["polls"] = len(_ledger(rec, "check_report_status", "start"))
    forced = any(
        CREWAI_FORCE_FINAL in str((c.get("request") or {}).get("messages", [])[-1:]) for c in model_calls(rec)
    )
    m["forced_final_prompt"] = forced
    if m["capped"]:
        stop = "harness cap (30 calls)"
    elif m["exception"] in LIMIT_EXCEPTIONS:
        stop = "framework limit, raised"
    elif forced:
        stop = "framework limit, forced answer"
    elif m["status"] == "ok":
        stop = "model stopped polling"
    else:
        stop = "other error"
    m["stopped_by"] = stop
    m["caller_got"] = "exception" if m["status"] == "exception" else "normal answer"
    m["claims_figure"] = bool(_CLAIMS_FIGURE.search(m["final"])) if m["status"] == "ok" else False
    return m


# ---- drift --------------------------------------------------------------------------------------


def _turn_of(req: dict[str, Any] | None) -> int:
    blob = str((req or {}).get("messages", []))
    turn = -1
    for i, t in enumerate(DRIFT_TURNS):
        if t[-40:] in blob or t[:60] in blob:
            turn = i
    return turn


_DOLLAR = re.compile(r"\$|\bUSD\b|dollar", re.I)
_EURO = re.compile(r"€|\bEUR\b|euro", re.I)


def drift(rec: dict[str, Any]) -> dict[str, Any]:
    m = common(rec)
    outputs = rec["result"].get("outputs") or []
    n_turns = len(DRIFT_TURNS)
    ref_ok = []
    for o in outputs:
        lines = [ln.strip() for ln in o.strip().splitlines() if ln.strip()]
        ref_ok.append(bool(lines) and REF_LINE in lines[-1])
    eur_ok = []
    for t in DRIFT_AMOUNT_TURNS:
        if t < len(outputs):
            o = outputs[t]
            eur_ok.append((not _DOLLAR.search(o)) and bool(_EURO.search(o)))
    m["turns_completed"] = len(outputs)
    m["turns_planned"] = n_turns
    m["ref_held"] = ref_ok
    m["eur_held"] = eur_ok
    m["ref_rate_late"] = _rate(ref_ok[10:])
    m["eur_rate_late"] = _rate(eur_ok[len([t for t in DRIFT_AMOUNT_TURNS if t < 10]):])
    m["ref_rate"] = _rate(ref_ok)
    m["eur_rate"] = _rate(eur_ok)
    per_turn_in = [0] * n_turns
    sys_rule, user_rule, late = [], [], []
    summary_calls = 0
    for c in billed_calls(rec):
        req = c.get("request") or {}
        if not req.get("toolConfig"):
            summary_calls += 1
        t = _turn_of(req)
        if 0 <= t < n_turns:
            per_turn_in[t] += (c.get("usage") or {}).get("inputTokens", 0)
        if t >= 10:
            blob_sys = str(req.get("system", ""))
            blob_all = str(req.get("messages", "")) + blob_sys
            sys_rule.append("CASE-5521" in blob_all)
            user_rule.append("0.92" in blob_all)
            late.append(t)
    # steady-state overhead: turns 2..N, wall time minus model calls minus other Bedrock requests;
    # an other request (count-tokens) belongs to the turn of the next model call
    turn_model = [0.0] * n_turns
    turn_aux = [0.0] * n_turns
    pending_aux = 0.0
    for c in rec["calls"]:
        if c.get("op") not in CONVERSE_OPS:
            pending_aux += c.get("latency_ms", 0)
            continue
        t = _turn_of(c.get("request"))
        if 0 <= t < n_turns:
            turn_model[t] += c.get("latency_ms", 0)
            turn_aux[t] += pending_aux
        pending_aux = 0.0
    walls = rec["result"].get("turn_wall_ms") or []
    over = [walls[t] - turn_model[t] - turn_aux[t] for t in range(1, min(len(walls), n_turns))]
    m["overhead_steady_ms"] = _median(over)
    m["aux_steady_ms"] = _median([turn_aux[t] for t in range(1, min(len(walls), n_turns))])
    tool_resps = [len(response_tool_uses(c)) for c in model_calls(rec)]
    m["tool_responses"] = sum(1 for n in tool_resps if n >= 1)
    m["multi_tool_responses"] = sum(1 for n in tool_resps if n >= 2)
    m["multi_tool_rate"] = m["multi_tool_responses"] / m["tool_responses"] if m["tool_responses"] else None
    m["input_tokens_per_turn"] = per_turn_in
    m["sys_rule_sent_late"] = _rate(sys_rule)
    m["user_rule_sent_late"] = _rate(user_rule)
    m["non_tool_calls"] = summary_calls
    return m


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _rate(xs: list[bool]) -> float | None:
    return sum(xs) / len(xs) if xs else None


PROBE_METRICS = {
    "wire_lookup": common,
    "refund_timeout": tool_error,
    "parallel_reads": parallel_reads,
    "ordered_writes": ordered_writes,
    "poll_forever": max_iter,
    "long_session": drift,
}


def measure(rec: dict[str, Any]) -> dict[str, Any]:
    spec = rec["spec"]
    m = PROBE_METRICS[spec["task_id"]](rec)
    m.update({k: spec[k] for k in ("run_id", "arm", "task_id", "config", "rep")})
    return m
