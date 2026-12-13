from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from teardown.probes import TASKS_BY_ID, spec_for
from teardown.proxy import ScriptedUpstream
from teardown.runner import arm_available, run_one
from teardown.scripted import Plan


def run_scripted(
    tmp_path: Path, arm: str, task_id: str, steps: list[dict[str, Any]], config: str = "default",
    call_cap: int = 40, **overrides: Any,
) -> dict[str, Any]:
    if not arm_available(arm):
        pytest.skip(f"environment for {arm} not installed (make setup)")
    task = TASKS_BY_ID[task_id]
    spec = spec_for(task, arm, config, 0)
    spec.update(overrides)
    return run_one(spec, ScriptedUpstream(Plan(steps)), tmp_path, call_cap=call_cap, timeout_s=240)
