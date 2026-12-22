#!/usr/bin/env python3
"""Execute the solution notebooks top-to-bottom and report failures (dry run with tests/fake_ollama.py,
or a real rehearsal on the course GPU).

    python tests/run_notebooks.py                 # all
    python tests/run_notebooks.py 1.4 2.1         # notebooks whose name starts with these prefixes
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "executed"


def run(path: Path, timeout=1800):
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    t0 = time.time()
    try:
        client.execute()
        status = "OK"
        err = ""
    except CellExecutionError as e:
        status = "FAIL"
        err = str(e)[-2500:]
    OUT.mkdir(exist_ok=True)
    nbformat.write(nb, OUT / path.name)
    return status, time.time() - t0, err


if __name__ == "__main__":
    prefixes = sys.argv[1:]
    files = sorted((ROOT / "solutions").glob("*.ipynb"))
    if prefixes:
        files = [f for f in files if any(f.name.startswith(p) for p in prefixes)]
    failed = 0
    for f in files:
        st, dt, err = run(f)
        print(f"{st:<5} {dt:7.1f}s  {f.name}")
        if err:
            failed += 1
            print(err, "\n" + "-" * 80)
    sys.exit(1 if failed else 0)
