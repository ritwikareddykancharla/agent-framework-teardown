"""Run one arm on one task in its own process, behind its own recording proxy.

Each framework lives in its own virtual environment (``.venvs/<arm>``) because their pinned
dependencies conflict; the control loop uses the project environment (``.venv``). The arm process
gets dummy AWS credentials, a fresh temporary HOME, and its Bedrock endpoint pointed at the proxy.
The run record combines the spec, the arm's result file, every captured model call and the tool
side-effect ledger.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from teardown.proxy import RecordingProxy, Upstream
from teardown.tools_impl import read_ledger

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("control", "langgraph", "openai_agents", "crewai")
ARM_ENV = {
    "control": ROOT / ".venv",
    "langgraph": ROOT / ".venvs" / "langgraph",
    "openai_agents": ROOT / ".venvs" / "openai-agents",
    "crewai": ROOT / ".venvs" / "crewai",
}
ARM_LABEL = {
    "control": "Control loop",
    "langgraph": "LangGraph",
    "openai_agents": "OpenAI Agents SDK",
    "crewai": "CrewAI",
}


def arm_python(arm: str) -> Path:
    return ARM_ENV[arm] / "bin" / "python"


def arm_available(arm: str) -> bool:
    return arm_python(arm).exists()


def arm_env(proxy_url: str, region: str, home: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": home,
        "TMPDIR": home,
        "PYTHONUNBUFFERED": "1",
        "PYTHONHASHSEED": "0",
        # Dummy credentials: the proxy re-signs; an arm that bypassed it would fail to authenticate.
        "AWS_ACCESS_KEY_ID": "AKIDTEARDOWNDUMMY000",
        "AWS_SECRET_ACCESS_KEY": "teardown-dummy-secret",
        "AWS_REGION": region,
        "AWS_DEFAULT_REGION": region,
        "AWS_REGION_NAME": region,
        "AWS_CONFIG_FILE": "/dev/null",
        "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
        "AWS_EC2_METADATA_DISABLED": "true",
        # boto3 (control, langchain-aws, crewai) and LiteLLM (openai-agents) endpoint overrides.
        "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": proxy_url,
        "AWS_BEDROCK_RUNTIME_ENDPOINT": proxy_url,
    }


def run_one(
    spec: dict[str, Any],
    upstream: Upstream,
    out_dir: Path,
    call_cap: int = 40,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    arm = spec["arm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    proxy = RecordingProxy(upstream, call_cap=call_cap, run_id=spec["run_id"])
    url = proxy.start()
    with tempfile.TemporaryDirectory(prefix="teardown-") as tmp:
        tmpd = Path(tmp)
        spec = {**spec, "ledger_path": str(tmpd / "ledger.jsonl"), "result_path": str(tmpd / "result.json")}
        (tmpd / "spec.json").write_text(json.dumps(spec))
        module = f"teardown.adapters.{arm}"
        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(
                [str(arm_python(arm)), "-m", module, str(tmpd / "spec.json")],
                env=arm_env(url, spec["region"], str(tmpd)),
                cwd=str(tmpd),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            rc, stderr = proc.returncode, proc.stderr
        except subprocess.TimeoutExpired as e:
            timed_out, rc = True, -9
            stderr = (e.stderr or b"").decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        wall_ms = round((time.perf_counter() - t0) * 1000, 1)
        proxy.stop()
        result_path = Path(spec["result_path"])
        result = json.loads(result_path.read_text()) if result_path.exists() else {
            "status": "harness_error", "outputs": [], "exception": {"type": "NoResultFile", "message": ""}}
        ledger = read_ledger(Path(spec["ledger_path"]))
    record = {
        "spec": {k: v for k, v in spec.items() if k not in ("ledger_path", "result_path")},
        "result": result,
        "calls": proxy.records,
        "ledger": ledger,
        "process": {"returncode": rc, "timed_out": timed_out, "wall_ms": wall_ms,
                    "stderr_tail": stderr.splitlines()[-30:]},
    }
    (out_dir / f"{spec['run_id']}.json").write_text(json.dumps(record, default=str))
    return record


def main() -> None:  # small manual entry point: python -m teardown.runner spec.json
    spec = json.loads(Path(sys.argv[1]).read_text())
    from teardown.proxy import BedrockUpstream

    upstream = BedrockUpstream(spec["region"], os.environ.get("AWS_PROFILE"))
    rec = run_one(spec, upstream, ROOT / "bench" / "raw" / "manual")
    print(json.dumps({"result": rec["result"], "calls": len(rec["calls"])}, indent=1))


if __name__ == "__main__":
    main()
