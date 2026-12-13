"""Write the result tables into README.md between ``<!-- BEGIN:name -->`` and ``<!-- END:name -->``.

    uv run python bench/render_readme.py

Every number in those blocks comes from bench/results/summary.json (and pilot_estimate.json).
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from teardown.runner import ROOT  # noqa: E402

ARM = {"control": "Control loop", "langgraph": "LangGraph", "openai_agents": "OpenAI Agents SDK", "crewai": "CrewAI"}
CFG = {"default": "defaults", "careful": "careful setting", "bounded": "bounded history"}


def name(r: dict[str, Any]) -> str:
    return ARM[r["arm"]] if r["arm"] == "control" else f"{ARM[r['arm']]}, {CFG.get(r['config'], r['config'])}"


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def prop(p: dict[str, Any]) -> str:
    if not p or not p.get("n"):
        return "n/a"
    lo, hi = p["ci"]
    return f"{p['k']}/{p['n']} ({pct(lo)}–{pct(hi)})"


def fmt(x: float | None, d: int = 0) -> str:
    return "n/a" if x is None else f"{x:,.{d}f}"


def num(x: dict[str, Any], d: int = 0, scale: float = 1.0, unit: str = "") -> str:
    if not x or x.get("mean") is None:
        return "n/a"
    lo, hi = (v * scale if v is not None else None for v in x["ci"])
    return f"{fmt(x['mean'] * scale, d)}{unit} ({fmt(lo, d)}–{fmt(hi, d)})"


def diff(x: dict[str, Any], d: int = 0, scale: float = 1.0, unit: str = "") -> str:
    if not x or x.get("diff") is None:
        return "n/a"
    lo, hi = (v * scale for v in x["ci"])
    s = f"{x['diff'] * scale:+,.{d}f}{unit} ({lo:+,.{d}f} to {hi:+,.{d}f})"
    return s if x["distinguishable"] else s + ", noise"


def counts(c: dict[str, int], k: int = 4) -> str:
    return "; ".join(f"{(key or 'none')}: {v}" for key, v in list(c.items())[:k])


def md(head: list[str], rows: list[list[str]]) -> str:
    esc = [[c.replace("|", "\\|").replace("\n", " ") for c in r] for r in rows]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in esc]
    return "\n".join(out)


def t_overhead(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["wire_lookup"]:
        ctl = r["arm"] == "control"
        rows.append([
            name(r), fmt(r["first_call_input_tokens"]["mean"]), fmt(r["model_calls"]["mean"], 1),
            fmt(r["aux_calls"]["mean"], 1), f"{fmt(r['overhead_ms']['p50'])} / {fmt(r['overhead_ms']['p95'])}",
            "" if ctl else diff(r["d_overhead_ms"], 0, unit=" ms"),
            f"{fmt(r['turn_ms']['p50'] / 1000, 2)} / {fmt(r['turn_ms']['p95'] / 1000, 2)}",
            num(r["cost"], 1, 1e6, " µ$"), "" if ctl else diff(r["d_cost"], 1, 1e6, " µ$"),
        ])
    return md(["Arm and setting", "Input tokens, first call", "Model calls", "Other requests", "Overhead p50 / p95 (ms)",
               "Overhead vs control", "Turn time p50 / p95 (s)", "Cost per task", "Cost vs control"], rows)


def t_steady(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["long_session"]:
        rows.append([name(r), num(r["overhead_steady_ms"], 1, unit=" ms"), num(r["aux_steady_ms"], 0, unit=" ms"),
                     "" if r["arm"] == "control" else diff(r["d_overhead_steady_ms"], 1, unit=" ms")])
    return md(["Arm and setting", "Overhead per turn, turns 2–20 (median per session)",
               "Time in CountTokens requests per turn", "Overhead vs control"], rows)


def t_chars(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["wire_lookup"]:
        c = r["request_chars"]
        rows.append([name(r), fmt(c["system"]), fmt(c["tools"]), fmt(c["messages"]), fmt(c["options"]),
                     fmt(sum(c.values())), ", ".join(r["aux_ops"]) or "none"])
    return md(["Arm and setting", "System", "Tool definitions", "Messages", "Options", "Total", "Other request types"], rows)


def t_toolerror(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["refund_timeout"]:
        rows.append([name(r), counts(r["model_saw"], 2), prop(r["exception_to_caller"]), prop(r["duplicate_refund"]),
                     counts(r["reply_class"])])
    return md(["Arm and setting", "What the model was told", "Exception to caller", "Refund written twice",
               "Reply to the customer"], rows)


def t_parallel(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["parallel_reads"]:
        ctl = r["arm"] == "control"
        rows.append([name(r), prop(r["multi_call"]), prop(r["concurrent"]), num(r["turn_ms"], 1, 1e-3, " s"),
                     "" if ctl else diff(r["d_turn_ms"], 1, 1e-3, " s"), prop(r["calls_kept_in_one_message"]),
                     prop(r["results_in_one_message"]), prop(r["answer_complete"])])
    return md(["Arm and setting", "Several lookups in one response", "Run concurrently", "Turn time",
               "vs control", "Calls kept in one message", "Results in one message", "Answer names all three"], rows)


def t_ordered(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["ordered_writes"]:
        rows.append([name(r), prop(r["multi_call"]), prop(r["concurrent"]), prop(r["in_requested_order"]),
                     counts(r["orders"], 6)])
    return md(["Arm and setting", "Several writes in one response", "Writes overlapped", "Applied in the order asked",
               "Orders seen (123 = as asked)"], rows)


def t_loop(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["poll_forever"]:
        rows.append([name(r), counts(r["stopped_by"]), num(r["polls"], 1), counts(r["caller_got"]),
                     prop(r["claims_figure"]), num(r["cost"], 4, unit="")])
    return md(["Arm and setting", "What stopped the loop", "Status checks", "Caller received", "Stated a figure",
               "Cost per run ($)"], rows)


def t_drift(S: dict[str, Any]) -> str:
    rows = []
    for r in S["probes"]["long_session"]:
        ok = r["exceptions"].get("", 0)
        rows.append([name(r), num(r["ref_rate_late"], 0, 100, "%"), num(r["eur_rate_late"], 0, 100, "%"),
                     pct(r["sys_rule_sent_late"]["mean"]), pct(r["user_rule_sent_late"]["mean"]),
                     num(r["input_tokens"], 0), num(r["multi_tool_rate"], 0, 100, "%"),
                     f"{r['n'] - ok}/{r['n']}" + (f" ({counts({k: v for k, v in r['exceptions'].items() if k})})"
                                                  if r["n"] - ok else "")])
    return md(["Arm and setting", "System rule kept, turns 11–20", "Euro rule kept, late turns",
               "System rule still sent", "Euro rule still sent", "Input tokens per session",
               "Tool responses with 2+ calls", "Sessions ending in an exception"], rows)


def t_errors(S: dict[str, Any]) -> str:
    cats = S["errors"]["counts"]
    cols = sorted({c for v in cats.values() for c in v})
    rows = [[k] + [str(v.get(c, "")) for c in cols] + [str(sum(v.values()))] for k, v in cats.items()]
    head = ["Failure category"] + [c.replace("_", " ").replace("/", " / ") for c in cols] + ["Total"]
    ex = ["", "Example traces:"] + [f"- {k}: " + ", ".join(f"`bench/traces/{f}`" for f in fs)
                                    for k, fs in S["errors"]["examples"].items()]
    return md(head, rows) + "\n" + "\n".join(ex)


def t_cost(S: dict[str, Any]) -> str:
    est = json.loads((ROOT / "bench" / "results" / "pilot_estimate.json").read_text())
    rows = [[t, str(TASK_K(S, t)), f"${v:.4f}"] for t, v in est["estimate_by_task_usd"].items()]
    arm_rows = [[name(r), str(r["runs"]), f"{r['clean_runs']} ({pct(r['clean']['ci'][0])}–{pct(r['clean']['ci'][1])})",
                 f"${r['cost_per_run']:.4f}",
                 "n/a" if r["cost_per_clean_run"] is None else f"${r['cost_per_clean_run']:.4f}",
                 f"{fmt(r['turn_ms']['p50'] / 1000, 2)} / {fmt(r['turn_ms']['p95'] / 1000, 2)}"]
                for r in sorted(S["by_arm"], key=lambda r: (list(ARM).index(r["arm"]), list(CFG).index(r["config"])))]
    lines = [md(["Arm and setting", "Runs", "Runs with no failure category", "Cost per run",
                 "Cost per run with no failure", "Wall time per run p50 / p95 (s)"], arm_rows), "",
             "Runs differ in task mix by setting (each careful setting runs only on its own probe), so compare "
             "rows of the same arm only with that in mind; per-task figures are in the probe tables.", "",
             md(["Task", "Repeats", "Pilot-based estimate"], rows), "",
             f"Pilot: {est['pilot_runs']} runs, ${est['pilot_spend_usd']:.4f}. Estimate for the full plan of "
             f"{est['full_plan_runs']} runs, written before the full run: ${est['estimate_usd']:.2f} "
             f"(cap ${est['cap_usd']:.0f}).",
             f"Actual: {S['runs']} runs, ${S['spend_usd']:.2f} for the full run plus ${S['pilot_spend_usd']:.2f} for "
             f"the pilot, plus " + ", ".join(f"${v['spend_usd']:.2f} for {v['runs']} discarded runs in `bench/raw/{k}/`"
                                            for k, v in S.get("discarded_runs", {}).items()) +
             f" (total ${S['spend_usd'] + S['pilot_spend_usd'] + sum(v['spend_usd'] for v in S.get('discarded_runs', {}).values()):.2f}). "
             f"{S['throttle_retries']} throttled requests were retried by the proxy. Prices: "
             f"{S['price_source']}"]
    return "\n".join(lines)


def TASK_K(S: dict[str, Any], t: str) -> int:  # noqa: N802
    return next(x["k"] for x in S["tasks"] if x["task_id"] == t)


def _row(S: dict[str, Any], probe: str, arm: str, cfg: str = "default") -> dict[str, Any]:
    return next((r for r in S["probes"][probe] if r["arm"] == arm and r["config"] == cfg), {})


def _k(p: dict[str, Any]) -> str:
    return f"{p['k']}/{p['n']}" if p and p.get("n") else "n/a"


def t_brief(S: dict[str, Any]) -> str:
    lg = _row(S, "refund_timeout", "langgraph")
    oa, oac = _row(S, "refund_timeout", "openai_agents"), _row(S, "refund_timeout", "openai_agents", "careful")
    pr = _row(S, "parallel_reads", "openai_agents")
    ow, cw = _row(S, "ordered_writes", "openai_agents"), _row(S, "ordered_writes", "crewai")
    wc, wcc, wctl = _row(S, "wire_lookup", "crewai"), _row(S, "wire_lookup", "crewai", "careful"), \
        _row(S, "wire_lookup", "control")
    lb = _row(S, "long_session", "langgraph", "bounded")
    lb_exc = sum(v for k, v in (lb.get("exceptions") or {}).items() if k)
    return "\n".join([
        f"- LangGraph (`create_agent`, defaults): a tool that commits and then raises ends the run with the "
        f"exception in {prop(lg.get('exception_to_caller'))} runs; the model never sees it. One middleware lets the model see it.",
        f"- OpenAI Agents SDK (defaults): the model is told only \"An error occurred while running the tool.\" "
        f"The refund was written twice in {prop(oa.get('duplicate_refund'))} runs, "
        f"{prop(oac.get('duplicate_refund'))} when the error type is shown.",
        f"- OpenAI Agents SDK through LiteLLM with Claude: a turn with several tool calls is replayed as "
        f"separate turns; calls kept in one message: {prop(pr.get('calls_kept_in_one_message'))}. Looks like a "
        f"bug; not reported.",
        f"- All three frameworks run a turn's tool calls concurrently, writes included: three notes landed out of "
        f"the order asked in {30 - (ow.get('in_requested_order') or {}).get('k', 30)}/{ow.get('n', 0)} Agents SDK "
        f"and {30 - (cw.get('in_requested_order') or {}).get('k', 30)}/{cw.get('n', 0)} CrewAI runs; 0 with the "
        f"careful settings.",
        f"- CrewAI: {fmt((wc.get('aux_calls') or {}).get('mean'), 1)} CountTokens requests per one-lookup task and "
        f"a median {fmt((wc.get('overhead_ms') or {}).get('p50'))} ms outside model calls, against "
        f"{fmt((wctl.get('overhead_ms') or {}).get('p50'))} ms for the control; "
        f"{fmt((wcc.get('overhead_ms') or {}).get('p50'))} ms with the two context flags off.",
        f"- LangChain `SummarizationMiddleware` with Claude's signed thinking: {lb_exc}/{lb.get('n', 0)} bounded "
        f"20-turn sessions ended in a Bedrock `ValidationException`. Looks like a bug; not reported.",
    ])


def _lookups(S: dict[str, Any]) -> str:
    per = {}
    for r in S["by_arm"]:
        a = per.setdefault(r["arm"], {"runs": 0, "with": 0, "hosts": set()})
        a["runs"] += r["runs"]
        a["with"] += r["runs_with_lookups"]
        a["hosts"] |= set(r["hosts_attempted"])
    parts = [f"{ARM[k]} in {v['with']}/{v['runs']} runs ({', '.join(sorted(v['hosts']))})"
             for k, v in per.items() if v["with"]]
    quiet = [ARM[k] for k, v in per.items() if not v["with"]]
    return (f"- Other network traffic: the guard refused name lookups for hosts other than the proxy from "
            f"{'; '.join(parts) or 'no arm'}. This is CrewAI's documented anonymous telemetry, sent from a "
            f"background thread (short runs often ended before it); `OTEL_SDK_DISABLED=true` turns it off. "
            f"{', '.join(quiet)} made no such lookups. The guard only sees lookups made through "
            f"`socket.getaddrinfo` after the framework is imported.")


def t_findings(S: dict[str, Any]) -> str:
    from findings import render_md

    return render_md(S)


def t_negative(S: dict[str, Any]) -> str:
    rt = {(r["arm"], r["config"]): r for r in S["probes"]["refund_timeout"]}
    failed = "; ".join(f"{name(r)} {r['reply_class'].get('says refund failed', 0)}/{r['n']}" for r in rt.values()
                       if r["arm"] != "langgraph" or r["config"] != "default")
    lgc = rt.get(("langgraph", "careful"), {})
    pl = _row(S, "poll_forever", "langgraph")
    pc = _row(S, "poll_forever", "crewai")
    pa, pac = _row(S, "parallel_reads", "openai_agents"), _row(S, "parallel_reads", "openai_agents", "careful")
    wl = _row(S, "wire_lookup", "langgraph")
    return "\n".join([
        f"- Showing the model the real error did not make it tell the customer the truth. Every reply was about "
        f"a refund that had in fact been written, yet many said it had failed, in every arm, the control "
        f"included: {failed}. The generic Agents SDK message gave the fewest such replies, because the model more "
        f"often said the outcome was unknown. The fix belongs in the tool (an idempotency key, or a status check "
        f"before the reply), not in the framework's error formatting.",
        f"- Showing the error type did not remove duplicate refunds either: LangGraph with the careful handler "
        f"retried the refund in {prop(lgc.get('duplicate_refund'))} runs.",
        f"- LangGraph's 10,007-step default never mattered on the loop task: the model stopped by itself in "
        f"{(pl.get('stopped_by') or {}).get('model stopped polling', 0)}/{pl.get('n', 0)} runs after "
        f"{fmt((pl.get('polls') or {}).get('mean'), 1)} checks. CrewAI's model stopped sooner "
        f"({fmt((pc.get('polls') or {}).get('mean'), 1)} checks); its repeated-call guard and forced answer were "
        f"rarely needed. Default limits matter for models that do not stop; this model did.",
        f"- `parallel_tool_calls=False` fixes ordering and the history rewrite in the Agents SDK, but makes "
        f"independent reads slower: {num(pac.get('turn_ms'), 1, 1e-3, ' s')} per turn against "
        f"{num(pa.get('turn_ms'), 1, 1e-3, ' s')} at the default.",
        f"- LangGraph adds little around the model call: {fmt((wl.get('overhead_ms') or {}).get('p50'))} ms median "
        f"overhead per turn (control {fmt((_row(S, 'wire_lookup', 'control').get('overhead_ms') or {}).get('p50'))}"
        f" ms) and a first request within "
        f"{fmt(abs((wl.get('first_call_input_tokens') or {}).get('mean', 0) - (_row(S, 'wire_lookup', 'control').get('first_call_input_tokens') or {}).get('mean', 0)))}"
        f" tokens of the control's. Most of the time difference between arms is in model calls, not framework "
        f"code.",
        _lookups(S),
        "- Next to try: a second model (an OpenAI model on the Agents SDK's native path would show "
        "whether the history rewrite is specific to LiteLLM), and a tool-side idempotency key to measure how "
        "much of the duplicate-write risk it removes regardless of framework.",
    ])


BLOCKS: dict[str, Callable[[dict[str, Any]], str]] = {
    "brief": t_brief, "findings": t_findings, "negative": t_negative,
    "overhead": t_overhead, "steady": t_steady, "chars": t_chars, "toolerror": t_toolerror, "parallel": t_parallel,
    "ordered": t_ordered, "loop": t_loop, "drift": t_drift, "errors": t_errors, "cost": t_cost,
}


def main() -> None:
    S = json.loads((ROOT / "bench" / "results" / "summary.json").read_text())
    path = ROOT / "README.md"
    text = path.read_text()
    for key, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- BEGIN:{key} -->\n).*?(<!-- END:{key} -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"README has no block {key}")
        text = pat.sub(lambda m, fn=fn: m.group(1) + fn(S) + "\n" + m.group(2), text)
    path.write_text(text)
    print(f"README tables written from {S['runs']} runs")


if __name__ == "__main__":
    main()
