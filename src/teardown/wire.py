"""Normalise captured Converse requests so that arms can be compared line by line.

A request is flattened into labelled lines (system text, one line per tool field, one line per
message block, one line per request option). Two arms' requests are compared on these lines: a
line present in both is "same", a line only in the arm is "added", a control line absent from
the arm is "missing".
"""

from __future__ import annotations

import json
import re
from typing import Any

CONVERSE_OPS = ("converse", "converse-stream")


def model_calls(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Calls that reached (or were refused at) a Converse endpoint, in order."""
    return [c for c in record["calls"] if c.get("op") in CONVERSE_OPS]


def billed_calls(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in model_calls(record) if not c.get("capped") and c.get("status") == 200]


_TOOL_ID = re.compile(r"id=[A-Za-z0-9_\-]+")


def _j(x: Any) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


def block_lines(prefix: str, block: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if "text" in block:
        out.append((f"{prefix} text", block["text"]))
    elif "toolUse" in block:
        tu = block["toolUse"]
        out.append((f"{prefix} toolUse", f"{tu.get('name')}({_j(tu.get('input'))}) id={tu.get('toolUseId')}"))
    elif "toolResult" in block:
        tr = block["toolResult"]
        texts = [c.get("text", _j(c)) for c in tr.get("content", [])]
        status = f" status={tr['status']}" if tr.get("status") else ""
        out.append((f"{prefix} toolResult", f"id={tr.get('toolUseId')}{status}: " + " | ".join(texts)))
    elif "reasoningContent" in block:
        rc = block["reasoningContent"]
        txt = rc.get("reasoningText", {}).get("text", "")
        out.append((f"{prefix} reasoning", f"[reasoning block, {len(txt)} chars of text]"))
    elif "cachePoint" in block:
        out.append((f"{prefix} cachePoint", _j(block["cachePoint"])))
    else:
        out.append((f"{prefix} other", _j(block)))
    return out


def request_lines(req: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Labelled lines in a stable order: options, system, tools, messages."""
    if not req:
        return []
    lines: list[tuple[str, str]] = []
    for key in sorted(req):
        if key in ("messages", "system", "toolConfig", "input"):
            continue
        lines.append((f"option {key}", _j(req[key])))
    for i, s in enumerate(req.get("system") or []):
        lines.append((f"system[{i}]", s.get("text", _j(s))))
    tc = req.get("toolConfig") or {}
    for key in sorted(k for k in tc if k != "tools"):
        lines.append((f"toolConfig {key}", _j(tc[key])))
    for t in tc.get("tools") or []:
        spec = t.get("toolSpec", t)
        name = spec.get("name", "?")
        lines.append((f"tool {name} description", spec.get("description", "")))
        lines.append((f"tool {name} schema", _j(spec.get("inputSchema", {}).get("json", spec.get("inputSchema")))))
    for i, m in enumerate(req.get("messages") or []):
        for b in m.get("content") or []:
            lines.extend(block_lines(f"message[{i}] {m.get('role')}", b))
    return lines


def compare(arm_req: dict[str, Any] | None, control_req: dict[str, Any] | None) -> list[dict[str, str]]:
    """Arm lines tagged against the control's lines, followed by control lines the arm lacks.

    Tags: "same" (identical line in the control), "changed" (the control has a line with the same
    label but different text, given as ``control_text``), "added" (no control line with that label),
    "missing" (a control line whose label the arm never sent). Message indices and tool-call ids are
    ignored when matching, so content that moved to another message still counts as the same.
    """

    def norm_label(label: str) -> str:
        return "message " + label.split("] ", 1)[1] if label.startswith("message[") else label

    def norm_text(text: str) -> str:
        return _TOOL_ID.sub("id=*", text)

    arm = request_lines(arm_req)
    ctl = request_lines(control_req)
    exact = [(norm_label(a), norm_text(b)) for a, b in ctl]
    left = list(range(len(ctl)))  # control lines not yet matched
    tags: list[dict[str, str] | None] = [None] * len(arm)
    for n, (label, text) in enumerate(arm):  # pass 1: identical lines
        k = (norm_label(label), norm_text(text))
        hit = next((i for i in left if exact[i] == k), None)
        if hit is not None:
            left.remove(hit)
            tags[n] = {"label": label, "text": text, "tag": "same"}
    for n, (label, text) in enumerate(arm):  # pass 2: same label, different text
        if tags[n] is not None:
            continue
        hit = next((i for i in left if exact[i][0] == norm_label(label)), None)
        if hit is not None:
            left.remove(hit)
            tags[n] = {"label": label, "text": text, "tag": "changed", "control_text": ctl[hit][1]}
        else:
            tags[n] = {"label": label, "text": text, "tag": "added"}
    out = [t for t in tags if t is not None]
    out += [{"label": ctl[i][0], "text": ctl[i][1], "tag": "missing"} for i in left]
    return out


def component_chars(req: dict[str, Any] | None) -> dict[str, int]:
    """Characters of each request part, a rough guide to where the input tokens go."""
    if not req:
        return {"system": 0, "tools": 0, "messages": 0, "options": 0}
    sys_chars = sum(len(s.get("text", "")) for s in req.get("system") or [])
    tools_chars = len(_j(req.get("toolConfig") or {}))
    msg_chars = len(_j(req.get("messages") or []))
    opt_chars = len(_j({k: v for k, v in req.items() if k not in ("system", "toolConfig", "messages")}))
    return {"system": sys_chars, "tools": tools_chars, "messages": msg_chars, "options": opt_chars}


def response_tool_uses(call: dict[str, Any]) -> list[dict[str, Any]]:
    resp = call.get("response") or {}
    content = ((resp.get("output") or {}).get("message") or {}).get("content") or []
    return [b["toolUse"] for b in content if "toolUse" in b]


def response_text(call: dict[str, Any]) -> str:
    resp = call.get("response") or {}
    content = ((resp.get("output") or {}).get("message") or {}).get("content") or []
    return "".join(b.get("text", "") for b in content)


def find_tool_result(req: dict[str, Any] | None, tool_use_id: str) -> dict[str, Any] | None:
    for m in (req or {}).get("messages") or []:
        for b in m.get("content") or []:
            if "toolResult" in b and b["toolResult"].get("toolUseId") == tool_use_id:
                return b["toolResult"]
    return None


def tool_result_text(tr: dict[str, Any] | None) -> str:
    if tr is None:
        return ""
    return " | ".join(c.get("text", _j(c)) for c in tr.get("content", []))
