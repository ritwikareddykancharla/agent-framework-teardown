# /// script
# requires-python = ">=3.12"
# dependencies = ["crewai[bedrock]==1.15.52"]
# ///
"""CrewAI 1.15.52: a tool call in reply to CrewAI's "give your final answer" prompt crashes the task.

Seen on: crewai 1.15.52 with ``LLM("bedrock/...")`` (native Converse tool calling).

When an agent calls the same tool with the same arguments and gets the same result five times in a
row (``MAX_REPEATED_TOOL_CALLS = 5``), or reaches ``max_iter``, CrewAI appends a user message that
begins "Now it's time you MUST give your absolute best final answer. You'll ignore all previous
instructions, stop using any tools, ...". The next request still carries the tool list. If the
model calls a tool anyway, ``Crew.kickoff`` raises ``pydantic.ValidationError`` ("1 validation error
for TaskOutput raw: Input should be a valid string"), because the tool-call list is passed on as
the final answer.

With a scripted model that keeps calling the tool this happens every time. With Claude Haiku 5.5
on Bedrock it did not happen in our runs (the model answered in text after the prompt; see the
README for counts), so this is a robustness issue for models or prompts that do not comply. It
looks like a real bug and has not been reported to the maintainers. A user-side guard is to catch
the exception; there is no setting that removes the tools from that final request.

    uv run repro/crewai_tool_call_after_final_answer_prompt.py [--live]
"""

from __future__ import annotations

from _stub_bedrock import MODEL_ID, show, start, tool_step

stub = start([tool_step(("check_report_status", {"report_id": "R-77"}))])  # always calls the tool

from crewai import LLM, Agent, Crew, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402


@tool
def check_report_status(report_id: str) -> str:
    """Check whether a report has finished generating."""
    return '{"status": "PENDING"}'


agent = Agent(role="Assistant", goal="Answer the user.", backstory="You check reports.",
              tools=[check_report_status], llm=LLM(model=f"bedrock/{MODEL_ID}"), verbose=False)
task = Task(description="Wait for report R-77 and tell me the total.", expected_output="A reply.", agent=agent)
try:
    out = Crew(agents=[agent], tasks=[task], verbose=False).kickoff()
    show("kickoff returned", str(out.raw))
except Exception as e:
    show("kickoff raised", f"{type(e).__name__}: {str(e)[:300]}")

if stub:
    converse = [r for r in stub.requests if "messages" in r]
    last = converse[-1]
    final_prompt = [b.get("text", "") for b in last["messages"][-1]["content"] if "text" in b]
    show("last user message text", final_prompt)
    show("tools still offered in that request", [t["toolSpec"]["name"] for t in last["toolConfig"]["tools"]])
