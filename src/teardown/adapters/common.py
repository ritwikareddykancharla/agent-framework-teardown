"""Shared entry point for every arm process.

``python -m teardown.adapters.<arm> spec.json`` loads the spec, blocks outbound network except the
proxy, builds the tools, calls the arm's ``run_turn`` once per user turn and writes a result file.
An exception raised by the framework ends the run and is recorded with its type and message;
nothing is retried here.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

from teardown import netguard
from teardown.tools_impl import Scenario, ToolEnv

# run_turn(spec, tools, turn_index, user_text, state) -> reply text
RunTurn = Callable[[dict[str, Any], list[Callable[..., str]], int, str, dict[str, Any]], str]


def versions(*dists: str) -> dict[str, str]:
    out = {}
    for d in dists:
        try:
            out[d] = metadata.version(d)
        except metadata.PackageNotFoundError:
            out[d] = "not installed"
    return out


Setup = Callable[[dict[str, Any], list[Callable[..., str]], dict[str, Any]], None]


def main(run_turn: RunTurn, dists: tuple[str, ...], setup: Setup | None = None) -> None:
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text())
    netguard.install()
    env = ToolEnv(Scenario.from_dict(spec.get("scenario")), Path(spec["ledger_path"]))
    tools = env.tools()
    result: dict[str, Any] = {
        "run_id": spec["run_id"],
        "arm": spec["arm"],
        "versions": versions(*dists),
        "outputs": [],
        "turn_wall_ms": [],
        "status": "ok",
    }
    state: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        if setup is not None:
            setup(spec, tools, state)
        result["setup_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        for i, text in enumerate(spec["turns"]):
            ts = time.perf_counter()
            reply = run_turn(spec, tools, i, text, state)
            result["turn_wall_ms"].append(round((time.perf_counter() - ts) * 1000, 1))
            result["outputs"].append(reply)
    except BaseException as e:  # noqa: BLE001 - we record whatever the framework raised
        result["status"] = "exception"
        result["exception"] = {
            "type": type(e).__name__,
            "module": type(e).__module__,
            "message": str(e)[:2000],
            "traceback_tail": traceback.format_exc().splitlines()[-12:],
        }
    result["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    result["hosts_attempted"] = netguard.attempted()
    result["notes"] = state.get("notes", {})
    Path(spec["result_path"]).write_text(json.dumps(result, indent=1, default=str))
