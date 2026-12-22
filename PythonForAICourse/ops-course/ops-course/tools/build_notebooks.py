#!/usr/bin/env python3
"""Build starter + solution notebooks from one source per module.

Sources live in ``src/<day>/<module>.py`` in "percent" format:

    # %% [markdown]
    # ## A heading
    # Text...

    # %%
    x = 1
    ### BEGIN SOLUTION
    answer = compute(x)
    ### END SOLUTION

    # %% [solution-only]     <- cell dropped from the starter (e.g. a check that gives the answer away)
    # %% [starter-only]      <- cell only in the starter

In the starter, every BEGIN/END SOLUTION block becomes ``...  # TODO`` at the
same indentation, so the starter stays valid Python.

    python tools/build_notebooks.py               # build all
    python tools/build_notebooks.py --execute     # build, then run every solution top to bottom
    python tools/build_notebooks.py 2.4 --execute # only modules whose name starts with 2.4
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
CELL_RE = re.compile(r"^# %%(?:\s*\[(?P<tag>[\w-]+)\])?\s*$")


def parse(source: str) -> list[dict]:
    cells, cur = [], None
    for line in source.splitlines():
        m = CELL_RE.match(line)
        if m:
            if cur:
                cells.append(cur)
            tag = m["tag"] or "code"
            cur = {"type": "markdown" if tag == "markdown" else "code",
                   "only": tag if tag in ("solution-only", "starter-only") else None, "lines": []}
            continue
        if cur is None:
            continue  # module docstring / header before first cell
        cur["lines"].append(line)
    if cur:
        cells.append(cur)
    out = []
    for c in cells:
        lines = c["lines"]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if c["type"] == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ("" if ln.strip() == "#" else ln) for ln in lines]
        if lines:
            out.append({**c, "text": "\n".join(lines)})
    return out


def strip_solutions(code: str) -> str:
    out, skipping, indent = [], False, ""
    for line in code.split("\n"):
        s = line.strip()
        if s.startswith("### BEGIN SOLUTION"):
            skipping, indent = True, line[: len(line) - len(line.lstrip())]
            continue
        if s.startswith("### END SOLUTION"):
            skipping = False
            out.append(f"{indent}...  # TODO: your code here")
            continue
        if not skipping:
            out.append(line)
    return "\n".join(out)


def remove_markers(code: str) -> str:
    return "\n".join(ln for ln in code.split("\n")
                     if not ln.strip().startswith(("### BEGIN SOLUTION", "### END SOLUTION")))


def build(src: Path) -> tuple[Path, Path]:
    cells = parse(src.read_text())
    day = src.parent.name
    nb_s, nb_t = new_notebook(), new_notebook()
    for nb in (nb_s, nb_t):
        nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}
    for c in cells:
        if c["type"] == "markdown":
            nb_s.cells.append(new_markdown_cell(c["text"]))
            nb_t.cells.append(new_markdown_cell(c["text"]))
            continue
        if c["only"] != "starter-only":
            nb_s.cells.append(new_code_cell(remove_markers(c["text"])))
        if c["only"] != "solution-only":
            nb_t.cells.append(new_code_cell(strip_solutions(c["text"])))
    starter = ROOT / "notebooks" / day / f"{src.stem}.ipynb"
    solution = ROOT / "solutions" / day / f"{src.stem}.ipynb"
    for path, nb in ((starter, nb_t), (solution, nb_s)):
        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, path)
        check_syntax(nb, path)
    return starter, solution


def check_syntax(nb, path: Path) -> None:
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code" or cell.source.lstrip().startswith("%%"):
            continue
        code = "\n".join(ln for ln in cell.source.split("\n") if not ln.lstrip().startswith(("!", "%")))
        try:
            compile(code, f"{path.name}[cell {i}]", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except SyntaxError as e:
            raise SystemExit(f"Syntax error in {path.relative_to(ROOT)} cell {i}: {e}")


def execute(path: Path, timeout: int = 600) -> float:
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(nb, path)  # keep outputs in the solution so instructors can show them
    return time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", nargs="?", default="")
    ap.add_argument("--execute", action="store_true", help="run each solution notebook and store outputs")
    args = ap.parse_args()
    srcs = sorted(p for p in SRC.glob("day*/*.py") if p.stem.startswith(args.prefix))
    if not srcs:
        print("no sources match", args.prefix)
        return 1
    failed = []
    for src in srcs:
        starter, solution = build(src)
        msg = f"built {src.stem}"
        if args.execute:
            try:
                msg += f"  executed in {execute(solution):.0f}s"
            except Exception as e:  # noqa: BLE001
                failed.append(src.stem)
                msg += f"  EXECUTION FAILED: {str(e).strip().splitlines()[-1][:300]}"
        print(msg, flush=True)
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
