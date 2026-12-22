"""Audit logging: who did what, when, with which arguments, and how it ended (module 1.6/1.7).

The ``@audited`` decorator writes one JSON line per call to ``output/audit.jsonl``.
Arguments whose names look secret are masked. Day 2 wraps every agent tool with it.
"""
from __future__ import annotations

import functools
import getpass
import json
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from labkit import OUTPUT_DIR
except ImportError:
    OUTPUT_DIR = Path("output")

AUDIT_FILE = OUTPUT_DIR / "audit.jsonl"
SECRET_WORDS = ("token", "password", "secret", "key", "credential")


def _mask(d: dict) -> dict:
    return {k: ("***" if any(w in k.lower() for w in SECRET_WORDS) else v) for k, v in d.items()}


def write_event(event: dict, path: Path | None = None) -> None:
    path = Path(path or AUDIT_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def audited(func=None, *, actor: str | None = None, path: Path | None = None):
    """Decorator: record each call (args masked), duration, and outcome."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            import inspect

            try:
                bound = inspect.signature(fn).bind_partial(*args, **kwargs)
                arguments = _mask({k: v for k, v in bound.arguments.items() if k != "self"})
            except TypeError:
                arguments = {"args": str(args), "kwargs": str(kwargs)}
            start = time.perf_counter()
            event = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "actor": actor or getpass.getuser(), "action": fn.__name__, "args": arguments}
            try:
                result = fn(*args, **kwargs)
                event.update(status="ok")
                return result
            except Exception as e:
                event.update(status="error", error=f"{type(e).__name__}: {e}")
                raise
            finally:
                event["duration_ms"] = round((time.perf_counter() - start) * 1000, 1)
                write_event(event, path)
        return wrapper
    return deco(func) if func else deco


def read_events(path: Path | None = None, last: int = 20) -> list[dict]:
    p = Path(path or AUDIT_FILE)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines()[-last:]]
