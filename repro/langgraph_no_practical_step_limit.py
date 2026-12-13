# /// script
# requires-python = ">=3.12"
# dependencies = ["langchain==1.6.0", "langgraph==1.3.3", "langchain-core==1.9.4", "langchain-aws==1.10.3"]
# ///
"""LangGraph 1.3.3: the default recursion limit is 10007 steps, so a looping agent is not stopped.

Seen on: langgraph 1.3.3, langchain 1.6.0, langchain-aws 1.10.3.

``langgraph._internal._config.DEFAULT_RECURSION_LIMIT`` is 10007 (overridable with the
``LANGGRAPH_DEFAULT_RECURSION_LIMIT`` environment variable); earlier LangGraph releases used 25. A
``create_agent`` agent takes two graph steps per model call, so the default allows about 5000 model
calls in one ``invoke``. Here a scripted model asks for the same status check 60 times and then
answers; the default lets all 60 rounds run. Documented behaviour, not a bug.

With ``ModelCallLimitMiddleware(run_limit=8, exit_behavior="error")``, the configuration a careful
user would set, the run stops after 8 model calls with an exception.

    uv run repro/langgraph_no_practical_step_limit.py [--live]
"""

from __future__ import annotations

from _stub_bedrock import LIVE, MODEL_ID, REGION, show, start, text_step, tool_step

stub = start([tool_step(("check_report_status", {"report_id": "R-77"}))] * 60 + [text_step("Still pending.")])

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import ModelCallLimitMiddleware  # noqa: E402
from langchain_aws import ChatBedrockConverse  # noqa: E402
from langgraph._internal._config import DEFAULT_RECURSION_LIMIT  # noqa: E402

show("DEFAULT_RECURSION_LIMIT", DEFAULT_RECURSION_LIMIT)
polls = 0


def check_report_status(report_id: str) -> str:
    """Check whether a report has finished generating."""
    global polls
    polls += 1
    return '{"status": "PENDING"}'


PROMPT = "Wait for report R-77 and tell me the total. Keep checking until it is ready."


def run(middleware: list) -> None:
    global polls
    polls = 0
    if stub:
        stub.requests.clear()
    model = ChatBedrockConverse(model=MODEL_ID, region_name=REGION)
    agent = create_agent(model, tools=[check_report_status], system_prompt="You check reports.", middleware=middleware)
    try:
        agent.invoke({"messages": [{"role": "user", "content": PROMPT}]}, {"recursion_limit": 200} if LIVE else None)
        show("result", f"returned normally after {polls} status checks")
    except Exception as e:
        show("result", f"{type(e).__name__} after {polls} status checks")


print("\n=== default")
run([])
print("\n=== careful: ModelCallLimitMiddleware(run_limit=8, exit_behavior='error')")
run([ModelCallLimitMiddleware(run_limit=8, exit_behavior="error")])
