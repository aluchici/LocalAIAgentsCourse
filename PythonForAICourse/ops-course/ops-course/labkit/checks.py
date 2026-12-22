"""Tiny self-check helper used in exercise notebooks.

    check(result == 42, "ports counted correctly", hint="did you include port 0?")

Prints a green tick when the condition holds; raises AssertionError with the hint
otherwise, so a failing check stops "Run all" at the right place.
"""
from __future__ import annotations


def check(condition: bool, message: str, hint: str = "") -> None:
    if condition:
        print(f"✅ {message}")
        return
    raise AssertionError(f"❌ {message}" + (f"\n   Hint: {hint}" if hint else ""))
