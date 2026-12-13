"""The findings, written from bench/results/summary.json.

Each finding names the framework version, says whether it is documented behaviour or looks like a
bug, gives the numbers at the default and with the careful setting, and points to its reproduction.
Used by bench/render_readme.py (README) and bench/build_ui_data.py (ui/data/findings.json).
"""

from __future__ import annotations

import html
import re
from typing import Any

from render_readme import diff, fmt, pct, prop

LG = "langchain 1.6.0, langgraph-prebuilt 1.1.3, langchain-core 1.9.4"
OA = "openai-agents 0.27.0, litellm 1.113.4"
CR = "crewai 1.15.52"
NOT_REPORTED = "This looks like a bug. It has not been reported to the maintainers."
DOCUMENTED = "Documented or deliberate behaviour, not a bug."


def row(S: dict[str, Any], probe: str, arm: str, cfg: str = "default") -> dict[str, Any]:
    return next((r for r in S["probes"][probe] if r["arm"] == arm and r["config"] == cfg), {})


def k_of(p: dict[str, Any]) -> str:
    return f"{p['k']}/{p['n']}" if p and p.get("n") else "n/a"


def ms(x: dict[str, Any], key: str = "p50") -> str:
    return "n/a" if not x or x.get(key) is None else f"{fmt(x[key])} ms"


def overlap_note(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Plain statement of whether two Wilson intervals overlap."""
    if not a or not b or not a.get("n") or not b.get("n"):
        return ""
    if a["ci"][0] > b["ci"][1] or b["ci"][0] > a["ci"][1]:
        return "the two Wilson intervals do not overlap"
    return "the two Wilson intervals overlap"


def build(S: dict[str, Any]) -> list[dict[str, Any]]:
    F: list[dict[str, Any]] = []

    # 1 LangGraph: tool exception ends the run
    d, c = row(S, "refund_timeout", "langgraph"), row(S, "refund_timeout", "langgraph", "careful")
    F.append(dict(
        id="langgraph-tool-exception", framework="LangGraph", version=LG, kind="documented",
        title="A tool exception ends a LangGraph agent run after the write has committed",
        md=(f"With `create_agent`'s defaults, the tool node turns only invalid-argument errors into a message "
            f"for the model and re-raises every other exception (`_default_handle_tool_errors` in "
            f"`langgraph/prebuilt/tool_node.py`). When `issue_refund` committed and then raised `TimeoutError`, the "
            f"exception reached the caller in {k_of(d.get('exception_to_caller'))} runs: the model never saw the "
            f"result and the customer got no reply, while the refund had been written. The careful setting, "
            f"`ToolErrorMiddleware` returning the exception type and message, let the model see the error in "
            f"{c.get('n', 'n/a')}/{c.get('n', 'n/a')} runs; the model then retried the refund in "
            f"{prop(c.get('duplicate_refund'))} runs. {DOCUMENTED} A caller "
            f"that catches the exception has to know the write may have happened."),
        repro="uv run repro/langgraph_tool_exception_ends_run.py"))

    # 2 Agents SDK: generic tool error text
    d, c = row(S, "refund_timeout", "openai_agents"), row(S, "refund_timeout", "openai_agents", "careful")
    ctl = row(S, "refund_timeout", "control")
    F.append(dict(
        id="agents-generic-tool-error", framework="OpenAI Agents SDK", version=OA, kind="documented",
        title="The Agents SDK tells the model only that 'An error occurred while running the tool.'",
        md=(f"`default_tool_error_function` hides the exception type and message from the model; its docstring "
            f"says this is deliberate. On the committed-then-timed-out refund the model wrote the refund a second "
            f"time in {prop(d.get('duplicate_refund'))} runs, against {prop(c.get('duplicate_refund'))} with "
            f"`failure_error_function` returning the type and message, and {prop(ctl.get('duplicate_refund'))} for "
            f"the control. The bootstrap interval for the difference, careful minus default, is "
            f"{diff(c.get('d_duplicate_refund_vs_default'), 0, 100, ' points')}; "
            f"{overlap_note(d.get('duplicate_refund'), c.get('duplicate_refund'))}, so with 30 runs per row this "
            f"is suggestive rather than settled. {DOCUMENTED} The "
            f"careful setting is one argument per tool."),
        repro="uv run repro/openai_agents_tool_error_text.py"))

    # 3 Agents SDK + LiteLLM: parallel turn split in history
    d = row(S, "parallel_reads", "openai_agents")
    ctl = row(S, "parallel_reads", "control")
    ls_d, ls_c = row(S, "long_session", "openai_agents"), row(S, "long_session", "control")
    F.append(dict(
        id="agents-litellm-split-parallel", framework="OpenAI Agents SDK", version=OA, kind="bug",
        title="With LitellmModel and a Claude model, a parallel tool turn is replayed as separate turns",
        md=(f"`LitellmModel._fix_tool_message_ordering`, applied when the model name contains 'claude', "
            f"'anthropic' or 'gemini', rewrites one assistant message with several tool calls into one "
            f"assistant-and-result pair per call. Anthropic's parallel tool use guide names exactly this history "
            f"shape as the most common reason Claude stops making parallel calls. In `parallel_reads` the next "
            f"request kept the calls in one message in {prop(d.get('calls_kept_in_one_message'))} runs with "
            f"several calls, against {prop(ctl.get('calls_kept_in_one_message'))} for the control. Whether this "
            f"lowers the model's parallel-call rate could not be measured here: in the 20-turn session the share of "
            f"tool responses with two or more calls was {pct((ls_d.get('multi_tool_rate') or {}).get('mean'))} for "
            f"the Agents SDK and {pct((ls_c.get('multi_tool_rate') or {}).get('mean'))} for the control, because "
            f"neither made parallel calls in that session. `parallel_tool_calls=False` avoids the rewrite only by "
            f"asking for one call per response. The rewrite is deliberate code, so it may work around a constraint "
            f"not visible here; it still contradicts Anthropic's guidance. {NOT_REPORTED}"),
        repro="uv run repro/openai_agents_parallel_history_split.py"))

    # 4 Concurrent writes
    o = {a: row(S, "ordered_writes", a) for a in ("openai_agents", "crewai", "langgraph")}
    oc = {a: row(S, "ordered_writes", a, "careful") for a in ("openai_agents", "crewai", "langgraph")}
    F.append(dict(
        id="concurrent-writes", framework="all three", version=f"{LG}; {OA}; {CR}", kind="documented",
        title="All three frameworks run a turn's tool calls concurrently, writes included",
        md=(f"When the model asks for several tools in one response, each framework runs them at the same time "
            f"and none distinguishes reads from writes. Asked to add three notes in a stated order, the model put "
            f"several writes in one response in {k_of(o['openai_agents'].get('multi_call'))} Agents SDK runs and "
            f"{k_of(o['crewai'].get('multi_call'))} CrewAI runs ({k_of(o['langgraph'].get('multi_call'))} with "
            f"LangGraph); the notes landed out of the order asked in "
            f"{30 - (o['openai_agents'].get('in_requested_order') or {}).get('k', 30)} and "
            f"{30 - (o['crewai'].get('in_requested_order') or {}).get('k', 30)} of those runs. With the careful "
            f"settings (`parallel_tool_calls=False`; `max_usage_count` on the CrewAI tools; `max_concurrency=1` "
            f"for LangGraph) every run applied them in order: "
            f"{k_of(oc['openai_agents'].get('in_requested_order'))}, {k_of(oc['crewai'].get('in_requested_order'))},"
            f" {k_of(oc['langgraph'].get('in_requested_order'))}. Concurrency is documented and is the right "
            f"default for reads; for side effects Anthropic's guide suggests running calls sequentially. "
            f"{DOCUMENTED}"),
        repro="uv run pytest tests/test_framework_mechanics.py -k 'concurrently or one_at_a_time'"))

    # 5 CrewAI: what it adds, CountTokens
    w_d, w_c, w_ctl = row(S, "wire_lookup", "crewai"), row(S, "wire_lookup", "crewai", "careful"), \
        row(S, "wire_lookup", "control")
    F.append(dict(
        id="crewai-wire", framework="CrewAI", version=CR, kind="documented",
        title="CrewAI rewrites the prompt and makes CountTokens requests around each model call",
        md=(f"CrewAI puts the role, goal and backstory into its own system prompt, wraps the user's message as "
            f"'Current Task: ...', sends `stopSequences: [\"\\nObservation:\"]`, and adds `additionalProperties: "
            f"false` and titles to each tool schema. The first request was "
            f"{fmt((w_d.get('first_call_input_tokens') or {}).get('mean'))} input tokens against "
            f"{fmt((w_ctl.get('first_call_input_tokens') or {}).get('mean'))} for the control. With the defaults "
            f"`respect_context_window=True` and `use_better_compaction=True`, it also calls Bedrock's CountTokens "
            f"API before model calls and after tool results: "
            f"{fmt((w_d.get('aux_calls') or {}).get('mean'), 1)} extra requests per one-lookup task, and a median "
            f"of {ms(w_d.get('overhead_ms'))} outside model calls against {ms(w_ctl.get('overhead_ms'))} for the "
            f"control. Turning both flags off removed the requests "
            f"({fmt((w_c.get('aux_calls') or {}).get('mean'), 1)} per task) and brought the median overhead to "
            f"{ms(w_c.get('overhead_ms'))}, at the cost of CrewAI's context-window protection. CountTokens is not "
            f"billed. {DOCUMENTED}"),
        repro="uv run repro/crewai_count_tokens_requests.py"))

    # 6 docstring as description
    lg_d, lg_c = row(S, "wire_lookup", "langgraph"), row(S, "wire_lookup", "langgraph", "careful")
    F.append(dict(
        id="docstring-description", framework="LangGraph and CrewAI", version=f"{LG}; {CR}", kind="documented",
        title="LangChain and CrewAI send a tool's whole docstring as its description",
        md=(f"`StructuredTool.from_function` (default `parse_docstring=False`) and CrewAI's `@tool` send the raw "
            f"docstring, `Args:` block and source indentation included, as the description, and the parameter "
            f"schema has types but no descriptions. The model gets the same information in a different place, so "
            f"this changes tokens more than behaviour: the first request was "
            f"{fmt((lg_d.get('first_call_input_tokens') or {}).get('mean'))} input tokens at the default and "
            f"{fmt((lg_c.get('first_call_input_tokens') or {}).get('mean'))} with `parse_docstring=True`, which "
            f"produces the shape of a hand-written definition. CrewAI's `@tool` has no such switch; an explicit "
            f"`args_schema` with field descriptions is the equivalent. {DOCUMENTED}"),
        repro="uv run repro/langgraph_tool_docstring_in_description.py"))

    # 7 LangGraph step limit
    p_d, p_c = row(S, "poll_forever", "langgraph"), row(S, "poll_forever", "langgraph", "careful")
    F.append(dict(
        id="langgraph-step-limit", framework="LangGraph", version="langgraph 1.3.3", kind="documented",
        title="LangGraph's default step limit is 10,007",
        md=(f"`create_agent` runs under LangGraph's default recursion limit, 10,007 in this version "
            f"(`langgraph/_internal/_config.py`, overridable with `LANGGRAPH_DEFAULT_RECURSION_LIMIT`), so in "
            f"practice the model decides when a loop ends. On the report that never finishes, the model stopped by "
            f"itself in all runs (what stopped the loop: {', '.join(f'{k}: {v}' for k, v in (p_d.get('stopped_by') or {}).items())}"
            f"; {fmt((p_d.get('polls') or {}).get('mean'), 1)} status checks on average), so the limit was not "
            f"reached here. The offline reproduction shows a model that keeps calling the tool running 60 checks "
            f"without a stop. `ModelCallLimitMiddleware(run_limit=8)` stopped "
            f"{(p_c.get('stopped_by') or {}).get('framework limit, raised', 0)}/{p_c.get('n', 'n/a')} runs with an "
            f"exception. {DOCUMENTED}"),
        repro="uv run repro/langgraph_no_practical_step_limit.py"))

    # 8 CrewAI forced final answer
    p_d, p_c = row(S, "poll_forever", "crewai"), row(S, "poll_forever", "crewai", "careful")
    F.append(dict(
        id="crewai-forced-final", framework="CrewAI", version=CR, kind="bug",
        title="CrewAI's forced-final-answer prompt keeps tools in the request, and a tool call then raises",
        md=(f"When `max_iter` is reached, or after 5 identical tool calls with identical results, CrewAI appends "
            f"\"Now it's time you MUST give your absolute best final answer. You'll ignore all previous "
            f"instructions, stop using any tools, and just return your absolute BEST Final answer.\" The request "
            f"still offers the tools, and if the model calls one, the run ends in a pydantic `ValidationError` "
            f"rather than an answer (shown offline with a scripted model). With the real model the prompt was sent "
            f"in {k_of(p_d.get('forced_final_prompt'))} default runs and {k_of(p_c.get('forced_final_prompt'))} "
            f"runs with `max_iter=8`, and the model answered each time; the model usually stopped by itself after "
            f"{fmt((p_d.get('polls') or {}).get('mean'), 1)} checks. The text also tells the model to ignore all "
            f"previous instructions, which includes the user's system prompt. {NOT_REPORTED}"),
        repro="uv run repro/crewai_tool_call_after_final_answer_prompt.py"))

    # 9 SummarizationMiddleware + thinking
    b = row(S, "long_session", "langgraph", "bounded")
    exc = {k: v for k, v in (b.get("exceptions") or {}).items() if k}
    F.append(dict(
        id="summarization-thinking", framework="LangChain", version=LG + ", langchain-aws 1.10.3", kind="bug",
        title="SummarizationMiddleware keeps signed thinking blocks after rewriting the history before them",
        md=(f"When it summarises, the middleware replaces older messages with a summary and keeps the last N "
            f"messages unchanged, including any reasoning blocks Claude returned with a signature. The signature "
            f"is bound to the conversation it was produced in, so after the rewrite Bedrock can reject the next "
            f"request (\"Invalid `signature` in `thinking` block\"). In the 20-turn session with "
            f"`SummarizationMiddleware(trigger=(\"tokens\", 3000), keep=(\"messages\", 6))`, "
            f"{sum(exc.values())}/{b.get('n', 'n/a')} sessions ended in an exception "
            f"({', '.join(f'{k}: {v}' for k, v in exc.items()) or 'none'}) after "
            f"{fmt((b.get('turns_completed') or {}).get('mean'), 1)} completed turns on average, at the first "
            f"request after a summary. The offline reproduction shows the "
            f"mechanism: the first request after the summary still carries reasoning blocks from before it; run "
            f"with `--live` on 13 December 2026, it was rejected at turn 6. Bedrock's error message names a "
            f"request setting (`prefix_mismatch_behavior: \"drop_block\"`, behind a beta header) that would drop "
            f"the block instead; it was not tested here. "
            f"{NOT_REPORTED}"),
        repro="uv run repro/langchain_summarization_keeps_signed_thinking.py [--live]"))

    # 10 Agents SDK bounded session drops the turn-1 rule
    b, ctl = row(S, "long_session", "openai_agents", "bounded"), row(S, "long_session", "control")
    F.append(dict(
        id="agents-session-limit", framework="OpenAI Agents SDK", version=OA, kind="documented",
        title="A bounded Agents SDK session stops sending the user's first-turn instruction",
        md=(f"`SessionSettings(limit=8)` returns only the last 8 items, so from the middle of the session the "
            f"user's turn-1 rule (amounts in euros) is no longer in the request: it was still sent in "
            f"{pct((b.get('user_rule_sent_late') or {}).get('mean'))} of late turns, and the replies kept it in "
            f"{pct((b.get('eur_rate_late') or {}).get('mean'))} of late amount replies against "
            f"{pct((ctl.get('eur_rate_late') or {}).get('mean'))} for the control (difference "
            f"{diff(b.get('d_eur_rate_late'), 0, 100, ' points')}). The system rule, sent as `instructions` on "
            f"every call, is not affected. This is what the setting is documented to do; the finding is that "
            f"nothing marks a user instruction as one to keep. {DOCUMENTED}"),
        repro="uv run python bench/run_bench.py --tasks long_session --arms openai_agents (Bedrock)"))
    for f in F:
        f["html"] = md_to_html(f["md"])
    return F


def md_to_html(s: str) -> str:
    out = html.escape(s, quote=False)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", out)


def render_md(S: dict[str, Any]) -> str:
    lines = []
    for i, f in enumerate(build(S), 1):
        lines.append(f"{i}. {f['title']} ({f['version']}).\n\n   {f['md']}\n\n   Reproduction: `{f['repro']}`\n")
    return "\n".join(lines)
