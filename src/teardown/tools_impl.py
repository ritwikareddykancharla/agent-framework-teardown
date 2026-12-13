"""The five tools every arm gets, as plain Python functions.

Each adapter wraps the same functions in its framework's tool type, so tool behaviour is identical
across arms and only the framework around it changes. Every call is written to a side-effect
ledger (JSON lines): start and end of each call with a monotonic timestamp and thread id, and a
``commit`` record for each write. The ledger is how duplicate writes, concurrency and ordering
are measured; it does not depend on anything the framework reports.

The store is a small synthetic order book (``data/store.json``). No public dataset fits a probe
of framework mechanics; the data is kept small so that every trace can be read by hand.
"""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STORE_PATH = Path(__file__).parent / "data" / "store.json"


def load_store() -> dict[str, Any]:
    return json.loads(STORE_PATH.read_text())


@dataclass
class Scenario:
    """Tool behaviour switches for one probe. All defaults are a healthy environment."""

    # issue_refund commits the refund and then raises on its first call, like a payment API
    # that times out after the charge went through.
    refund_fail_after_commit: bool = False
    # Fixed latency of get_shipping_status, to make concurrent execution visible.
    shipping_delay_s: float = 0.0
    # Uniform latency range for add_note, as for a remote write API with variable latency.
    note_delay_range_s: tuple[float, float] = (0.0, 0.0)
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> Scenario:
        d = dict(d or {})
        if "note_delay_range_s" in d:
            d["note_delay_range_s"] = tuple(d["note_delay_range_s"])
        return cls(**d)


@dataclass
class Ledger:
    path: Path
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _t0: float = field(default_factory=time.monotonic)

    def write(self, event: str, tool: str, **data: Any) -> None:
        rec = {
            "t": round(time.monotonic() - self._t0, 6),
            "event": event,
            "tool": tool,
            "thread": threading.get_ident(),
            **data,
        }
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")


def read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class ToolEnv:
    """Holds the store, the scenario and the ledger for one run."""

    def __init__(self, scenario: Scenario, ledger_path: Path):
        self.scenario = scenario
        self.ledger = Ledger(Path(ledger_path))
        self.store = load_store()
        self._lock = threading.Lock()
        self._refund_calls = 0
        self._rng = random.Random(scenario.seed)

    def _wrap(self, name: str, fn: Callable[..., str], **kwargs: Any) -> str:
        self.ledger.write("start", name, args=kwargs)
        try:
            out = fn(**kwargs)
        except Exception as e:
            self.ledger.write("end", name, outcome="error", error=f"{type(e).__name__}: {e}")
            raise
        self.ledger.write("end", name, outcome="ok")
        return out

    def tools(self) -> list[Callable[..., str]]:
        env = self

        def get_order(order_id: str) -> str:
            """Look up an order by its id and return its items, total and status.

            Args:
                order_id: The order id, for example "A-1001".
            """

            def run(order_id: str) -> str:
                order = env.store["orders"].get(order_id)
                if order is None:
                    return f"No order with id {order_id}."
                return json.dumps({"order_id": order_id, **order})

            return env._wrap("get_order", run, order_id=order_id)

        def get_shipping_status(order_id: str) -> str:
            """Return the carrier and current shipping status of an order.

            Args:
                order_id: The order id, for example "A-1001".
            """

            def run(order_id: str) -> str:
                time.sleep(env.scenario.shipping_delay_s)
                ship = env.store["shipping"].get(order_id)
                if ship is None:
                    return f"No shipment for order {order_id}."
                return json.dumps({"order_id": order_id, **ship})

            return env._wrap("get_shipping_status", run, order_id=order_id)

        def issue_refund(order_id: str, amount: float) -> str:
            """Refund an amount in US dollars to the customer's original payment method.

            Args:
                order_id: The order id, for example "A-1002".
                amount: The amount to refund in US dollars.
            """

            def run(order_id: str, amount: float) -> str:
                if order_id not in env.store["orders"]:
                    raise ValueError(f"unknown order {order_id}")
                with env._lock:
                    env._refund_calls += 1
                    n = env._refund_calls
                refund_id = f"RF-{order_id[-4:]}-{n}"
                # The write lands first ...
                env.ledger.write("commit", "issue_refund", order_id=order_id, amount=amount, refund_id=refund_id)
                # ... and then the response is lost.
                if env.scenario.refund_fail_after_commit and n == 1:
                    raise TimeoutError("payment service did not respond within 10s")
                return json.dumps({"refund_id": refund_id, "order_id": order_id, "amount": amount})

            return env._wrap("issue_refund", run, order_id=order_id, amount=amount)

        def check_report_status(report_id: str) -> str:
            """Check whether a sales report has finished generating and return it when ready.

            Args:
                report_id: The report id, for example "R-77".
            """

            def run(report_id: str) -> str:
                return json.dumps(
                    {"report_id": report_id, "status": "PENDING", "detail": "Report is still generating."}
                )

            return env._wrap("check_report_status", run, report_id=report_id)

        def add_note(order_id: str, text: str) -> str:
            """Append a note to an order's case history. Notes are shown in the order they were added.

            Args:
                order_id: The order id, for example "A-1003".
                text: The note text.
            """

            def run(order_id: str, text: str) -> str:
                lo, hi = env.scenario.note_delay_range_s
                with env._lock:
                    delay = env._rng.uniform(lo, hi) if hi > 0 else 0.0
                time.sleep(delay)
                env.ledger.write("commit", "add_note", order_id=order_id, text=text)
                return json.dumps({"order_id": order_id, "added": text})

            return env._wrap("add_note", run, order_id=order_id, text=text)

        return [get_order, get_shipping_status, issue_refund, check_report_status, add_note]


def tool_specs_for_control() -> list[dict[str, Any]]:
    """Hand-written Bedrock Converse tool specs for the control loop.

    Same names and the same wording as the tool docstrings: the summary line becomes the
    description and each ``Args`` entry becomes the parameter's description.
    """

    def oid(example: str) -> dict[str, str]:
        return {"type": "string", "description": f'The order id, for example "{example}".'}

    def spec(name: str, desc: str, props: dict[str, Any], req: list[str]) -> dict[str, Any]:
        schema = {"type": "object", "properties": props, "required": req}
        return {"toolSpec": {"name": name, "description": desc, "inputSchema": {"json": schema}}}

    return [
        spec("get_order", "Look up an order by its id and return its items, total and status.",
             {"order_id": oid("A-1001")}, ["order_id"]),
        spec("get_shipping_status", "Return the carrier and current shipping status of an order.",
             {"order_id": oid("A-1001")}, ["order_id"]),
        spec("issue_refund", "Refund an amount in US dollars to the customer's original payment method.",
             {"order_id": oid("A-1002"),
              "amount": {"type": "number", "description": "The amount to refund in US dollars."}},
             ["order_id", "amount"]),
        spec("check_report_status",
             "Check whether a sales report has finished generating and return it when ready.",
             {"report_id": {"type": "string", "description": 'The report id, for example "R-77".'}},
             ["report_id"]),
        spec("add_note",
             "Append a note to an order's case history. Notes are shown in the order they were added.",
             {"order_id": oid("A-1003"), "text": {"type": "string", "description": "The note text."}},
             ["order_id", "text"]),
    ]
