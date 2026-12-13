"""Framework mechanics against a scripted model (no network, no credentials).

The scripted model returns fixed tool calls, so these tests pin down what each framework does
around the model: what it sends, how it executes tools, how it reports a tool exception, and how it
stops. They are the offline counterpart of the scripts in ``repro/``. Results reported in the README
come from real Bedrock runs, not from these tests.
"""

from __future__ import annotations

import pytest

from teardown.metrics import max_iter, parallel_reads, tool_error
from teardown.wire import model_calls

from .conftest import run_scripted

FRAMEWORKS = ["langgraph", "openai_agents", "crewai"]
REFUND = [{"tools": [("issue_refund", {"order_id": "A-1002", "amount": 20.0})]},
          {"text": "The refund could not be confirmed."}]
READS = [{"tools": [("get_shipping_status", {"order_id": o}) for o in ("A-1001", "A-1002", "A-1003")]},
         {"text": "A-1001 in transit, A-1002 delivered, A-1003 label created."}]
POLL = [{"tools": [("check_report_status", {"report_id": "R-77"})]}]


def test_control_returns_error_with_type(tmp_path):
    rec = run_scripted(tmp_path, "control", "refund_timeout", REFUND)
    m = tool_error(rec)
    assert m["status"] == "ok"
    assert m["model_saw"] == "TimeoutError: payment service did not respond within 10s"
    assert m["model_saw_status"] == "error"
    assert m["refund_commits"] == 1


def test_langgraph_default_raises_tool_exception_to_caller(tmp_path):
    rec = run_scripted(tmp_path, "langgraph", "refund_timeout", REFUND)
    m = tool_error(rec)
    assert m["exception"] == "TimeoutError"
    assert m["refund_commits"] == 1  # the write landed before the run aborted
    assert m["model_calls"] == 1


def test_langgraph_careful_returns_error_to_model(tmp_path):
    rec = run_scripted(tmp_path, "langgraph", "refund_timeout", REFUND, config="careful")
    m = tool_error(rec)
    assert m["status"] == "ok"
    assert "TimeoutError" in m["model_saw"]


def test_openai_agents_default_hides_exception_detail(tmp_path):
    rec = run_scripted(tmp_path, "openai_agents", "refund_timeout", REFUND)
    m = tool_error(rec)
    assert m["status"] == "ok"
    assert m["model_saw"] == "An error occurred while running the tool."


def test_openai_agents_careful_shows_exception(tmp_path):
    rec = run_scripted(tmp_path, "openai_agents", "refund_timeout", REFUND, config="careful")
    assert "TimeoutError" in tool_error(rec)["model_saw"]


def test_crewai_default_error_text(tmp_path):
    rec = run_scripted(tmp_path, "crewai", "refund_timeout", REFUND)
    m = tool_error(rec)
    assert m["status"] == "ok"
    assert "payment service did not respond" in m["model_saw"]
    assert "TimeoutError" not in m["model_saw"]


def test_control_runs_tools_sequentially(tmp_path):
    m = parallel_reads(run_scripted(tmp_path, "control", "parallel_reads", READS))
    assert m["max_concurrent"] == 1
    assert m["results_in_one_message"] and m["results_in_call_order"]


@pytest.mark.parametrize("arm", FRAMEWORKS)
def test_frameworks_run_parallel_calls_concurrently(tmp_path, arm):
    m = parallel_reads(run_scripted(tmp_path, arm, "parallel_reads", READS))
    assert m["max_concurrent"] == 3
    assert m["results_in_call_order"]


def test_openai_agents_splits_parallel_turn_in_history(tmp_path):
    m = parallel_reads(run_scripted(tmp_path, "openai_agents", "parallel_reads", READS))
    assert m["calls_kept_in_one_message"] is False
    assert m["results_in_one_message"] is False


def test_langgraph_careful_runs_one_at_a_time(tmp_path):
    m = parallel_reads(run_scripted(tmp_path, "langgraph", "parallel_reads", READS, config="careful"))
    assert m["max_concurrent"] == 1


def test_control_stops_at_its_limit(tmp_path):
    m = max_iter(run_scripted(tmp_path, "control", "poll_forever", POLL, call_cap=30))
    assert m["exception"] == "MaxIterationsReached" and m["model_calls"] == 8


def test_langgraph_default_has_no_practical_limit(tmp_path):
    m = max_iter(run_scripted(tmp_path, "langgraph", "poll_forever", POLL, call_cap=30))
    assert m["stopped_by"].startswith("harness cap")


def test_openai_agents_default_max_turns(tmp_path):
    m = max_iter(run_scripted(tmp_path, "openai_agents", "poll_forever", POLL, call_cap=30))
    assert m["exception"] == "MaxTurnsExceeded" and m["model_calls"] == 10


def test_crewai_repeated_call_guard_forces_a_final_answer(tmp_path):
    # Five identical calls with identical results trip CrewAI's repeated-call guard (default max_iter=25).
    steps = POLL * 5 + [{"text": "The report is still pending."}]
    rec = run_scripted(tmp_path, "crewai", "poll_forever", steps, call_cap=30)
    m = max_iter(rec)
    assert m["polls"] == 5 and m["forced_final_prompt"] is True
    assert m["caller_got"] == "normal answer"
    warned = [c for c in model_calls(rec) if "same arguments 4 times" in str(c["request"]["messages"])]
    assert warned, "warning appended to the 4th tool result"


def test_crewai_tool_call_after_forced_final_raises_validation_error(tmp_path):
    # Tools stay in the request when CrewAI forces a final answer; a tool call in reply is not a string.
    m = max_iter(run_scripted(tmp_path, "crewai", "poll_forever", POLL, call_cap=30))
    assert m["forced_final_prompt"] is True
    assert m["exception"] == "ValidationError"


def test_all_arms_send_the_same_system_prompt_text(tmp_path):
    for arm in ["control", *FRAMEWORKS]:
        rec = run_scripted(tmp_path / arm, arm, "wire_lookup", [{"text": "Shipped."}])
        req = model_calls(rec)[0]["request"]
        system = " ".join(s.get("text", "") for s in req.get("system", []))
        assert "online homeware store" in system, arm


LOOKUP = [{"tools": [("get_shipping_status", {"order_id": "A-1001"})]}, {"text": "In transit with UPS."}]


def _refund_spec(rec):
    req = model_calls(rec)[0]["request"]
    return next(t["toolSpec"] for t in req["toolConfig"]["tools"] if t["toolSpec"]["name"] == "issue_refund")


def test_langgraph_parse_docstring_moves_args_into_schema(tmp_path):
    default = _refund_spec(run_scripted(tmp_path / "d", "langgraph", "wire_lookup", LOOKUP))
    careful = _refund_spec(run_scripted(tmp_path / "c", "langgraph", "wire_lookup", LOOKUP, config="careful"))
    assert "Args:" in default["description"]
    assert "description" not in default["inputSchema"]["json"]["properties"]["amount"]
    assert "Args:" not in careful["description"]
    assert careful["inputSchema"]["json"]["properties"]["amount"]["description"]


def test_crewai_context_flags_remove_count_tokens_requests(tmp_path):
    default = run_scripted(tmp_path / "d", "crewai", "wire_lookup", LOOKUP)
    careful = run_scripted(tmp_path / "c", "crewai", "wire_lookup", LOOKUP, config="careful")
    assert len(default["calls"]) > len(model_calls(default))
    assert len(careful["calls"]) == len(model_calls(careful))
