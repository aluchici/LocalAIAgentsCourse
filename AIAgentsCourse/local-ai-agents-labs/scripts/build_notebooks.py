#!/usr/bin/env python3
"""Build the notebooks from src_notebooks/*.py (jupytext 'percent' format).

  solutions/<name>.ipynb  - complete code
  labs/<name>.ipynb       - exercise version: code between
                                ### BEGIN SOLUTION
                                ### END SOLUTION
                            is replaced by a placeholder that raises NotImplementedError.

    python scripts/build_notebooks.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import jupytext
import nbformat

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src_notebooks"
SOL_RE = re.compile(r"^([ \t]*)### BEGIN SOLUTION[^\n]*\n(.*?)^[ \t]*### END SOLUTION[^\n]*\n?", re.S | re.M)


def exercise_version(code: str, n: int) -> str:
    def repl(m):
        indent = m.group(1)
        return (f"{indent}# ✍️ YOUR CODE HERE  (exercise {n}; solution in ../solutions/)\n"
                f"{indent}raise NotImplementedError(\"exercise {n}: complete this cell\")\n")
    return SOL_RE.sub(repl, code)


def strip_markers(code: str) -> str:
    return re.sub(r"^[ \t]*### (BEGIN|END) SOLUTION[^\n]*\n?", "", code, flags=re.M)


def build(path: Path):
    nb = jupytext.read(path)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    sol = nbformat.from_dict(nb)
    lab = nbformat.from_dict(nbformat.reads(nbformat.writes(nb), as_version=4))
    ex = 0
    for c_sol, c_lab in zip(sol.cells, lab.cells):
        if c_sol.cell_type != "code":
            continue
        if "### BEGIN SOLUTION" in c_sol.source:
            ex += 1
            c_lab.source = exercise_version(c_lab.source, ex)
        c_sol.source = strip_markers(c_sol.source)
    for d, b in ((ROOT / "solutions", sol), (ROOT / "labs", lab)):
        d.mkdir(exist_ok=True)
        nbformat.write(b, d / (path.stem + ".ipynb"))
    return ex


if __name__ == "__main__":
    files = sorted(SRC.glob("*.py")) if len(sys.argv) == 1 else [Path(a) for a in sys.argv[1:]]
    for f in files:
        n = build(f)
        print(f"  {f.stem:<40} {n} exercise(s)")
