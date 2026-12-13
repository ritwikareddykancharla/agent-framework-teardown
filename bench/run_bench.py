"""Run the probe plan against Amazon Bedrock.

    uv run python bench/run_bench.py --pilot          # k=1 per cell, writes the cost estimate
    uv run python bench/run_bench.py                  # full plan (k from each task), resumable

Each run is written to ``bench/raw/runs/<run_id>.json`` as soon as it finishes; a run whose file
exists is skipped, so an interrupted bench continues where it stopped. The bench stops starting new
runs once recorded spend reaches ``--stop-at`` dollars.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from teardown.pricing import call_cost
from teardown.probes import MODEL_ID, REGION, plan
from teardown.proxy import BedrockUpstream
from teardown.runner import ROOT, arm_available, run_one

RAW = ROOT / "bench" / "raw" / "runs"
PILOT = ROOT / "bench" / "raw" / "pilot"


def record_cost(rec: dict) -> float:
    return sum(call_cost(c.get("model_id") or MODEL_ID, c.get("usage")) for c in rec["calls"] if c.get("op") != "count-tokens")


def spent(dirs: list[Path]) -> float:
    total = 0.0
    for d in dirs:
        for p in d.glob("*.json"):
            total += record_cost(json.loads(p.read_text()))
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--k", type=int)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--stop-at", type=float, default=13.0, help="dollars; cap is $15")
    args = ap.parse_args()

    out = PILOT if args.pilot else RAW
    out.mkdir(parents=True, exist_ok=True)
    jobs = plan(k_override=1 if args.pilot else args.k, tasks=args.tasks)
    if args.arms:
        jobs = [(t, s) for t, s in jobs if s["arm"] in args.arms]
    jobs = [(t, s) for t, s in jobs if arm_available(s["arm"])]
    todo = [(t, s) for t, s in jobs if not (out / f"{s['run_id']}.json").exists()]
    print(f"{len(jobs)} runs planned, {len(todo)} to do", flush=True)

    upstream = BedrockUpstream(REGION, os.environ.get("AWS_PROFILE"))
    total = spent([RAW, PILOT])
    print(f"spend so far ${total:.4f}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        it = iter(todo)
        for task, spec in it:
            if total >= args.stop_at:
                break
            futs[pool.submit(run_one, spec, upstream, out, task.call_cap)] = spec
            if len(futs) >= args.workers * 2:
                break
        while futs:
            for fut in as_completed(list(futs)):
                spec = futs.pop(fut)
                try:
                    rec = fut.result()
                    c = record_cost(rec)
                    total += c
                    status = rec["result"].get("status")
                    exc = rec["result"].get("exception", {}).get("type", "")
                    print(f"[{time.time() - t0:6.0f}s] {spec['run_id']:<55} {status:<10} {exc:<28} "
                          f"calls={len(rec['calls']):>3} ${c:.4f} total=${total:.3f}", flush=True)
                except Exception as e:  # harness failure; the run file is not written, so it reruns
                    print(f"HARNESS ERROR {spec['run_id']}: {e!r}", file=sys.stderr, flush=True)
                nxt = next(it, None)
                if nxt is not None and total < args.stop_at:
                    task, s = nxt
                    futs[pool.submit(run_one, s, upstream, out, task.call_cap)] = s
                break
    print(f"done; spend ${total:.4f}", flush=True)


if __name__ == "__main__":
    main()
