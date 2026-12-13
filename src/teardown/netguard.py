"""Block and record outbound name lookups from an arm's process.

The arm may reach only the local recording proxy. Any other host name the framework tries to
resolve (telemetry, model price lists, tracing exporters) is recorded and refused, so the run
makes no traffic the harness cannot see and the record shows what the framework attempted.
"""

from __future__ import annotations

import socket
import threading
from typing import Any

ALLOWED = {"127.0.0.1", "localhost", "::1"}
_attempted: dict[str, int] = {}
_lock = threading.Lock()
_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    real = socket.getaddrinfo

    def guarded(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name in ALLOWED or name == "None":
            return real(host, *args, **kwargs)
        with _lock:
            _attempted[name] = _attempted.get(name, 0) + 1
        raise socket.gaierror(socket.EAI_NONAME, f"blocked by harness: {name}")

    socket.getaddrinfo = guarded  # type: ignore[assignment]
    _installed = True


def attempted() -> dict[str, int]:
    with _lock:
        return dict(sorted(_attempted.items()))
