"""Generates doc/architecture.excalidraw. Run from the repository root:

    python3 doc/make_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg

The .excalidraw file opens and edits at excalidraw.com; doc/architecture.svg is the rendered copy
shown in the README.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "agent-framework-teardown: same model, tools and tasks; every request recorded at the wire",
    "Black arrows: data path.   Red dashed arrows: injected tool failure and failure handling.",
)

W = 250
X = [40, 360, 680, 1000, 1320]
R = lambda i: X[i] + W  # noqa: E731
C = lambda i: X[i] + W // 2  # noqa: E731

# row 1: Bedrock and its failure handling
d.box("bed", X[3], 100, W, 110, "Amazon Bedrock, us-west-2\nConverse, Claude Haiku 5.5\n(us.anthropic.claude-haiku-5-5)",
      bg=BG_VIOLET, stroke=STROKE_VIOLET, size=14)
d.box("cap", X[4], 100, W, 110, "Throttling: retry with\nbackoff in the proxy;\ncall cap per run -> 400;\nspend >= $13: stop", bg=BG_RED,
      stroke=RED, size=14)

# row 2: the run path
H = 150
d.box("bench", X[0], 300, W, H, "bench/run_bench.py\n6 tasks x 4 arms x\nconfigs x k repeats;\n6 runs at a time,\nresumable", bg=BG_GRAY, size=14)
d.box("runner", X[1], 300, W, H, "runner.run_one\nsubprocess in the arm's\nown venv; dummy AWS keys;\nendpoint -> proxy URL", bg=BG_BLUE,
      stroke=STROKE_BLUE, size=14)
d.box("arm", X[2], 300, W, H, "Arm process\ncontrol loop | LangGraph |\nAgents SDK (LiteLLM) |\nCrewAI; default or\ncareful configuration", bg=BG_BLUE,
      stroke=STROKE_BLUE, size=14)
d.box("proxy", X[3], 300, W, H, "Recording proxy\n(127.0.0.1)\nkeeps request + response,\nSigV4 re-sign, forward;\n<= 6 in flight", bg=BG_BLUE,
      stroke=STROKE_BLUE, size=14)

# row 3: tools and the raw record
d.box("tools", X[2], 560, W, 120, "Tools + ledger\nsynthetic order store;\nstart / commit / end\ntimes per call", bg=BG_GREEN,
      stroke=STROKE_GREEN, size=14)
d.box("faults", X[1], 560, W, 120, "Scenario per task\nrefund commits then\nTimeoutError; 1 s lookups;\nreport never ready", bg=BG_RED,
      stroke=RED, size=14)
d.box("raw", X[3], 560, W, 120, "bench/raw/runs.jsonl.gz\ncalls on the wire,\ntool ledger, replies,\nexceptions", bg=BG_YELLOW,
      stroke=STROKE_YELLOW, size=14)

# row 4: analysis and outputs
d.box("ana", X[3], 780, W, 100, "bench/analyze.py\nmetrics per run, Wilson and\nbootstrap intervals,\ndiffs vs control", bg=BG_GRAY, size=14)
d.box("res", X[2], 780, W, 100, "bench/results/*.json\nbench/traces/\n(failure examples)", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=14)
d.box("gen", X[1], 780, W, 100, "render_readme.py\nbuild_ui_data.py\n(tables, wire diff)", bg=BG_GRAY, size=14)
d.box("ui", X[0], 780, W, 100, "FastAPI service\nUI at /: side-by-side\nwire view; POST /api/run", bg=BG_GRAY, size=14)

# data path
d.arrow([(R(0), 375), (X[1], 375)], start="bench", end="runner", label="spec", label_at=(R(0) + 18, 350))
d.arrow([(R(1), 375), (X[2], 375)], start="runner", end="arm", label="start", label_at=(R(1) + 16, 350))
d.arrow([(R(2), 345), (X[3], 345)], start="arm", end="proxy", label="Converse", label_at=(R(2) + 4, 320))
d.arrow([(X[3], 405), (R(2), 405)], start="proxy", end="arm", label="reply", label_at=(R(2) + 14, 410))
d.arrow([(C(3), 300), (C(3), 210)], start="proxy", end="bed", label="signed", label_at=(C(3) + 10, 244))
d.arrow([(C(2) - 40, 450), (C(2) - 40, 560)], start="arm", end="tools", label="call", label_at=(C(2) - 92, 494))
d.arrow([(C(3), 450), (C(3), 560)], start="proxy", end="raw", label="wire log", label_at=(C(3) + 10, 494))
d.arrow([(R(2), 620), (X[3], 620)], start="tools", end="raw", label="ledger", label_at=(R(2) + 14, 596))
d.arrow([(C(3), 680), (C(3), 780)], start="raw", end="ana", label="records", label_at=(C(3) + 10, 716))
d.arrow([(X[3], 830), (R(2), 830)], start="ana", end="res", label="JSON", label_at=(R(2) + 16, 806))
d.arrow([(X[2], 830), (R(1), 830)], start="res", end="gen", label="read", label_at=(R(1) + 18, 806))
d.arrow([(X[1], 830), (R(0), 830)], start="gen", end="ui", label="ui/data", label_at=(R(0) + 6, 806))

# failure path
d.arrow([(R(1), 620), (X[2], 620)], start="faults", end="tools", color=RED, dashed=True, label="inject",
        label_at=(R(1) + 14, 596))
d.arrow([(C(2) + 40, 560), (C(2) + 40, 450)], start="tools", end="arm", color=RED, dashed=True, label="exception",
        label_at=(C(2) + 50, 494))
d.arrow([(R(3), 345), (C(4), 345), (C(4), 210)], start="proxy", end="cap", color=RED, dashed=True, label="throttled",
        label_at=(C(4) + 10, 300))

d.save("doc/architecture.excalidraw")
print("wrote doc/architecture.excalidraw")
