"""Pack the raw run records into one compressed file for the repository, and unpack them again.

    uv run python bench/archive.py pack     # bench/raw/runs/*.json -> bench/raw/runs.jsonl.gz
    uv run python bench/archive.py unpack   # the reverse; skipped when runs/ is already populated

Most requests repeat the previous request of the same run and add messages at the end, so a
request whose fields match the previous one and whose messages extend it is stored as the new
messages only. The unpacked records are identical to the originals (checked on pack).
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "bench" / "raw" / "runs"
PILOT = ROOT / "bench" / "raw" / "pilot"
RAW_DIR = ROOT / "bench" / "raw"
ARCHIVES = {RUNS: RAW_DIR / "runs.jsonl.gz", PILOT: RAW_DIR / "pilot.jsonl.gz",
            # superseded runs, kept for the spend total: first pilot and first control run
            RAW_DIR / "pilot_v1": RAW_DIR / "pilot_v1.jsonl.gz", RAW_DIR / "control_v1": RAW_DIR / "control_v1.jsonl.gz"}


def _encode(rec: dict[str, Any]) -> dict[str, Any]:
    rec = json.loads(json.dumps(rec))
    prev: dict[str, Any] | None = None
    for c in rec["calls"]:
        req = c.get("request")
        if c.get("op") not in ("converse", "converse-stream") or not isinstance(req, dict):
            continue
        if prev is not None:
            same_rest = {k: v for k, v in req.items() if k != "messages"} == {
                k: v for k, v in prev.items() if k != "messages"}
            pm, m = prev.get("messages", []), req.get("messages", [])
            if same_rest and len(m) >= len(pm) and m[: len(pm)] == pm:
                c["request"] = {"_delta_prefix": len(pm), "_tail": m[len(pm):]}
        prev = req
    return rec


def _decode(rec: dict[str, Any]) -> dict[str, Any]:
    prev: dict[str, Any] | None = None
    for c in rec["calls"]:
        req = c.get("request")
        if c.get("op") not in ("converse", "converse-stream") or not isinstance(req, dict):
            continue
        if "_delta_prefix" in req:
            assert prev is not None
            full = {k: v for k, v in prev.items() if k != "messages"}
            full["messages"] = prev.get("messages", [])[: req["_delta_prefix"]] + req["_tail"]
            c["request"] = req = full
        prev = req
    return rec


def pack() -> None:
    for src, dst in ARCHIVES.items():
        files = sorted(src.glob("*.json"))
        if not files:
            continue
        with gzip.open(dst, "wt", encoding="utf-8", compresslevel=9) as f:
            for p in files:
                rec = json.loads(p.read_text())
                enc = _encode(rec)
                assert _decode(json.loads(json.dumps(enc))) == rec, p.name
                f.write(json.dumps(enc, separators=(",", ":")) + "\n")
        print(f"{len(files)} records -> {dst.relative_to(ROOT)} ({dst.stat().st_size / 1e6:.1f} MB)")


def unpack() -> None:
    for dst, src in ARCHIVES.items():
        if not src.exists() or any(dst.glob("*.json")):
            continue
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        with gzip.open(src, "rt", encoding="utf-8") as f:
            for line in f:
                rec = _decode(json.loads(line))
                (dst / f"{rec['spec']['run_id']}.json").write_text(json.dumps(rec, indent=1))
                n += 1
        print(f"{src.relative_to(ROOT)} -> {n} records in {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]]()
