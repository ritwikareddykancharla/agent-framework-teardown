"""Turn the k=1 pilot into a cost estimate for the full plan (written before the full run)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from teardown.metrics import common
from teardown.probes import TASKS_BY_ID, plan
from teardown.runner import ROOT


def main() -> None:
    pilot = ROOT / "bench" / "raw" / "pilot"
    cost: dict[tuple[str, str, str], float] = {}
    calls: dict[tuple[str, str, str], int] = {}
    for p in pilot.glob("*.json"):
        r = json.loads(p.read_text())
        s = r["spec"]
        m = common(r)
        cost[(s["task_id"], s["arm"], s["config"])] = m["cost"]
        calls[(s["task_id"], s["arm"], s["config"])] = m["model_calls"]
    est, missing = 0.0, []
    per_task: dict[str, float] = {}
    for task, spec in plan():
        key = (spec["task_id"], spec["arm"], spec["config"])
        if key not in cost:
            missing.append("/".join(key))
            continue
        est += cost[key]
        per_task[task.task_id] = per_task.get(task.task_id, 0.0) + cost[key]
    out = {
        "written": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pilot_runs": len(cost),
        "pilot_spend_usd": sum(cost.values()),
        "full_plan_runs": len(plan()),
        "estimate_usd": est,
        "estimate_by_task_usd": per_task,
        "k_by_task": {t: TASKS_BY_ID[t].k for t in per_task},
        "cells_missing_from_pilot": sorted(set(missing)),
        "cap_usd": 15.0,
    }
    path = ROOT / "bench" / "results" / "pilot_estimate.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
