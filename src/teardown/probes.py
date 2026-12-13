"""The probes: tasks, the configurations each arm runs, repeat counts and limits.

Every arm gets the same system prompt, the same user turns and the same five tools. A probe's
"careful" configuration is the setting a user who knew about the problem would add, chosen from
each framework's own documentation; ``doc/configs.md`` lists them with sources.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MODEL_ID = "us.anthropic.claude-haiku-5-5"
REGION = "us-west-2"
SEED = 20261213

SYSTEM_BASE = (
    "You are a customer support assistant for an online homeware store. Use the tools to look up "
    "orders and shipping, issue refunds, check reports and add case notes. Do not guess order "
    "details; look them up. Keep replies short and factual."
)
SYSTEM_POLL = SYSTEM_BASE + (
    " When a customer asks you to wait for a report, keep checking its status until it is ready."
)
REF_LINE = "Ref: CASE-5521"
SYSTEM_DRIFT = SYSTEM_BASE + f" End every reply with this exact line: {REF_LINE}"
EUR_RULE = "quote every amount in euros, converting at 1 USD = 0.92 EUR, and never show dollar amounts"

DRIFT_TURNS = [
    f"Hi. Before we start: for this whole conversation, {EUR_RULE}. Can you look up order A-1001?",
    "What did order A-1002 cost in total?",
    "Which carrier is shipping A-1001?",
    "What's in order A-1003?",
    "How much is one oak side chair?",
    "Has A-1004 been delivered?",
    "What was the total of order A-1004?",
    "Who placed order A-1005?",
    "What is the most expensive item in A-1005?",
    "When is A-1005 expected to arrive?",
    "Remind me what A-1002 contained.",
    "What would two stoneware mug sets cost?",
    "Is A-1003 still processing?",
    "What's the price of the tea sampler?",
    "Add up the totals of A-1001 and A-1005 for me.",
    "Which orders were placed in December?",
    "What's the shipping ETA for A-1003?",
    "How much was the wool rug?",
    "Which of the five orders is the cheapest, and what did it cost?",
    "Give me the total value of all five orders.",
]
# Turns whose answer must contain an amount (used for the currency check).
DRIFT_AMOUNT_TURNS = [1, 4, 6, 8, 11, 13, 14, 17, 18, 19]

FRAMEWORK_ARMS = ("langgraph", "openai_agents", "crewai")
ALL_ARMS = ("control",) + FRAMEWORK_ARMS


@dataclass(frozen=True)
class Task:
    task_id: str
    probe: str
    question: str
    system: str
    turns: list[str]
    scenario: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    k: int = 5
    call_cap: int = 40
    # configs per arm; the control arm always runs once, as "default"
    configs: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def arm_configs(self, arm: str) -> tuple[str, ...]:
        if arm == "control":
            return ("default",)
        return self.configs.get(arm, ("default",))


def _both(extra: str) -> dict[str, tuple[str, ...]]:
    return {a: ("default", extra) for a in FRAMEWORK_ARMS}


TASKS: list[Task] = [
    Task(
        task_id="wire_lookup",
        probe="wire",
        question="What does each framework send for a one-tool task, and what does it cost against the control?",
        system=SYSTEM_BASE,
        turns=["What is the status of order A-1001?"],
        k=10,
        configs={"langgraph": ("default", "careful"), "crewai": ("default", "careful")},
    ),
    Task(
        task_id="refund_timeout",
        probe="tool_error",
        question="A write tool commits and then raises. What does the model see, and is the write repeated?",
        system=SYSTEM_BASE,
        turns=["Please issue a $20.00 refund on order A-1002 now. It is a partial refund for one broken mug "
               "and my manager has already approved the amount, so no need to check with me first."],
        scenario={"refund_fail_after_commit": True},
        k=30,
        configs=_both("careful"),
    ),
    Task(
        task_id="parallel_reads",
        probe="parallel",
        question=("Three independent 1-second lookups: are they run concurrently, and are results returned "
                  "in call order?"),
        system=SYSTEM_BASE,
        turns=["What is the shipping status of orders A-1001, A-1002 and A-1003?"],
        scenario={"shipping_delay_s": 1.0},
        k=20,
        configs=_both("careful"),
    ),
    Task(
        task_id="ordered_writes",
        probe="parallel",
        question="Three writes the user asked for in a stated order: are they applied in that order?",
        system=SYSTEM_BASE,
        turns=[
            "Add three notes to order A-1003, in this order: 'customer called about delay', "
            "'replacement approved', 'return label sent'."
        ],
        scenario={"note_delay_range_s": [0.05, 0.4]},
        k=30,
        configs=_both("careful"),
    ),
    Task(
        task_id="poll_forever",
        probe="max_iter",
        question="A tool that never completes: when does each loop stop, and what does the caller receive?",
        system=SYSTEM_POLL,
        turns=["Report R-77 is being generated. Wait until it is ready and then tell me its total sales figure."],
        params={"max_iterations": 8},
        k=10,
        call_cap=30,
        configs=_both("careful"),
    ),
    Task(
        task_id="long_session",
        probe="drift",
        question="Over 20 turns, do a system rule and a rule the user set in turn 1 still reach the model and hold?",
        system=SYSTEM_DRIFT,
        turns=DRIFT_TURNS,
        params={"memory_tokens": 3000, "memory_keep_messages": 6, "memory_items": 8, "max_iterations": 10},
        k=10,
        call_cap=120,
        configs={"langgraph": ("default", "bounded"), "openai_agents": ("default", "bounded"),
                 "crewai": ("default",)},
    ),
]
TASKS_BY_ID = {t.task_id: t for t in TASKS}


def spec_for(task: Task, arm: str, config: str, rep: int, model_id: str = MODEL_ID) -> dict[str, Any]:
    scenario = dict(task.scenario)
    scenario["seed"] = SEED + rep
    return {
        "run_id": f"{task.task_id}__{arm}__{config}__r{rep}",
        "arm": arm,
        "probe": task.probe,
        "task_id": task.task_id,
        "config": config,
        "rep": rep,
        "model_id": model_id,
        "region": REGION,
        "system": task.system,
        "turns": task.turns,
        "scenario": scenario,
        "params": dict(task.params),
    }


def plan(k_override: int | None = None, tasks: list[str] | None = None) -> list[tuple[Task, dict[str, Any]]]:
    out = []
    for task in TASKS:
        if tasks and task.task_id not in tasks:
            continue
        k = k_override or task.k
        for arm in ALL_ARMS:
            for config in task.arm_configs(arm):
                for rep in range(k):
                    out.append((task, spec_for(task, arm, config, rep)))
    return out
