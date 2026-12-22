"""A small but complete agent harness (module 2.3 builds this step by step; this is the reference).

A *harness* is everything around the model that turns it into an agent:
    loop            model -> tools -> model ... until done or budget exhausted
    tools           with permissions: read (free), write (logged), approval (human must approve)
    sandbox         untrusted code runs in a separate, limited process
    memory          durable notes that survive the conversation (with provenance)
    compaction      when the context gets long, old turns are summarised
    sub-agents      a fresh context for a sub-task; only the result comes back
    skills          procedures on disk, loaded only when needed (progressive disclosure)
    events          every step is observable (for tracing, evaluation and audit)
"""
from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import CFG, ROOT, RUNTIME
from .guards import Budget, BudgetExceeded
from .tools import Tool, ToolRegistry, Trace, tool


# ============================================================================ skills
@dataclass
class Skill:
    name: str
    description: str
    path: Path

    def body(self) -> str:
        text = (self.path / "SKILL.md").read_text(encoding="utf-8")
        return text.split("---", 2)[2].strip() if text.startswith("---") else text


def load_skills(skills_dir: Path | str | None = None) -> dict[str, Skill]:
    d = Path(skills_dir or ROOT / "skills")
    out = {}
    for f in sorted(d.glob("*/SKILL.md")):
        text = f.read_text(encoding="utf-8")
        meta = {}
        if text.startswith("---"):
            for line in text.split("---", 2)[1].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"')
        out[meta.get("name", f.parent.name)] = Skill(meta.get("name", f.parent.name), meta.get("description", ""), f.parent)
    return out


# ============================================================================ memory
class Memory:
    """Durable memory in SQLite with provenance.  Entries written by an agent start as 'proposed' and
    are only used after review (defence against memory poisoning, OWASP ASI06)."""

    def __init__(self, path: Path | str | None = None, namespace: str = "default", auto_approve: bool = False):
        self.path = Path(path or RUNTIME / "agent_memory.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ns, self.auto = namespace, auto_approve
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS mem (id INTEGER PRIMARY KEY, ns TEXT, ts REAL, text TEXT, source TEXT, status TEXT)")

    def remember(self, text: str, source: str = "agent") -> int:
        status = "approved" if (self.auto or source == "human") else "proposed"
        cur = self.db.execute("INSERT INTO mem (ns, ts, text, source, status) VALUES (?,?,?,?,?)", (self.ns, time.time(), text, source, status))
        self.db.commit()
        return cur.lastrowid

    def approve(self, mem_id: int, ok: bool = True):
        self.db.execute("UPDATE mem SET status=? WHERE id=?", ("approved" if ok else "rejected", mem_id))
        self.db.commit()

    def recall(self, query: str = "", limit: int = 10, include_proposed: bool = False) -> list[dict]:
        rows = self.db.execute("SELECT id, ts, text, source, status FROM mem WHERE ns=? ORDER BY ts DESC", (self.ns,)).fetchall()
        words = set(re.findall(r"\w{4,}", query.lower()))
        out = []
        for r in rows:
            if r[4] == "rejected" or (r[4] == "proposed" and not include_proposed):
                continue
            if words and not words & set(re.findall(r"\w{4,}", r[2].lower())):
                continue
            out.append({"id": r[0], "text": r[2], "source": r[3], "status": r[4]})
        return out[:limit]

    def all(self):
        import pandas as pd
        return pd.read_sql_query("SELECT * FROM mem WHERE ns=?", self.db, params=(self.ns,))

    def clear(self):
        self.db.execute("DELETE FROM mem WHERE ns=?", (self.ns,))
        self.db.commit()


# ============================================================================ sandbox
BANNED_IMPORTS = {"os", "subprocess", "socket", "shutil", "ctypes", "requests", "httpx", "urllib", "pathlib", "importlib", "sys", "multiprocessing"}
BANNED_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint"}


def check_code(code: str) -> list[str]:
    """Static policy check before running model-written code (cheap first layer)."""
    problems = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            problems += [f"import of '{m}' is not allowed" for m in mods if m in BANNED_IMPORTS]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            problems.append(f"call to '{node.func.id}' is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            problems.append(f"dunder attribute access '{node.attr}' is not allowed")
    return problems


def run_sandboxed(code: str, timeout: float = 10, mem_mb: int = 512) -> str:
    """Run Python in a separate process: static check, empty temp dir, minimal env, CPU/memory limits (Linux),
    hard timeout.  NOTE: this is a teaching sandbox. Production agents use containers/microVMs/gVisor or a
    policy runtime (e.g. NVIDIA OpenShell in NemoClaw) with no network egress."""
    problems = check_code(code)
    if problems:
        return "REFUSED by sandbox policy: " + "; ".join(problems)
    with tempfile.TemporaryDirectory(prefix="sbx_") as d:
        script = Path(d) / "main.py"
        script.write_text(code, encoding="utf-8")
        pre = None
        if os.name == "posix":
            def pre():  # noqa: E306
                import resource
                resource.setrlimit(resource.RLIMIT_CPU, (int(timeout), int(timeout)))
                resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
                resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        try:
            p = subprocess.run([sys.executable, "-I", "-S", str(script)], cwd=d, capture_output=True, text=True, timeout=timeout,
                               env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"}, preexec_fn=pre)
            out = (p.stdout + ("\nSTDERR:\n" + p.stderr if p.stderr else ""))[-3000:]
            return out or "(no output - use print())"
        except subprocess.TimeoutExpired:
            return f"ERROR: timeout after {timeout}s"


# ============================================================================ harness
@dataclass
class RunResult:
    answer: object
    messages: list
    trace: Trace
    events: list = field(default_factory=list)
    stopped: str = "done"


class Harness:
    def __init__(self, llm, tools: list[Tool] | None = None, system: str = "You are a helpful agent.", model: str | None = None,
                 max_steps: int = 12, context_budget_tokens: int = 5000, keep_last: int = 6, skills: dict | None = None,
                 memory: Memory | None = None, approver: Callable[[str, dict], bool] | None = None, enable_python: bool = False,
                 enable_subagents: bool = True, budget: Budget | None = None, on_event: Callable | None = None,
                 summarizer_model: str | None = None, name: str = "agent", think=None):
        self.llm, self.model, self.system, self.name = llm, model or CFG.model("main"), system, name
        self.max_steps, self.ctx_budget, self.keep_last = max_steps, context_budget_tokens, keep_last
        self.skills = skills or {}
        self.memory = memory
        self.summarizer_model = summarizer_model or CFG.model("small")
        self.budget = budget
        self.on_event = on_event or (lambda e: None)
        self.think = think
        self.user_tools = list(tools or [])
        self.reg = ToolRegistry(self.user_tools, approver=approver)
        self._add_builtin_tools(enable_python, enable_subagents)
        self.events: list[dict] = []

    # ---- built-in tools
    def _add_builtin_tools(self, enable_python, enable_subagents):
        h = self
        if self.skills:
            @tool
            def load_skill(name: str) -> str:
                """Load the full instructions of a skill listed in your system prompt. Do this before working on a task the skill covers.
                Args:
                  name: skill name
                """
                s = h.skills.get(name)
                if not s:
                    return f"unknown skill '{name}'. Available: {list(h.skills)}"
                h._emit("skill_loaded", name=name)
                return s.body()
            self.reg.add(load_skill)
        if self.memory is not None:
            @tool
            def remember(note: str) -> str:
                """Save a durable note for future tasks (it will be reviewed by a human before it is used).
                Args:
                  note: one short fact or lesson, no personal data
                """
                mid = h.memory.remember(note, source=h.name)
                h._emit("memory_proposed", id=mid, note=note)
                return f"saved as proposal #{mid} (pending human review)"
            self.reg.add(remember)
        if enable_python:
            @tool(permission="approval")
            def run_python(code: str) -> str:
                """Run a short Python snippet in a sandbox (no files, no network, 10 s limit) and return stdout. Use print().
                Args:
                  code: python source code
                """
                return run_sandboxed(code)
            self.reg.add(run_python)
        if enable_subagents:
            @tool(max_chars=2500)
            def delegate(task: str, tools: list[str]) -> str:
                """Give a self-contained sub-task to a sub-agent with a fresh, empty context and only the listed tools.
                Use it for independent investigations whose details you do not need, only the conclusion.
                Args:
                  task: complete instructions for the sub-agent, including all ids/values it needs
                  tools: names of tools the sub-agent may use
                """
                allowed = [t for t in h.user_tools if t.name in tools]
                sub = Harness(h.llm, allowed, system="You are a focused sub-agent. Complete the task with the tools, then answer concisely with the facts found.",
                              model=h.model, max_steps=6, enable_subagents=False, name=f"{h.name}/sub", on_event=h.on_event, think=h.think)
                h._emit("subagent_start", task=task[:200], tools=tools)
                res = sub.run(task)
                h._emit("subagent_end", answer=str(res.answer)[:300], tokens=res.trace.totals())
                return str(res.answer)
            self.reg.add(delegate)

    def _emit(self, kind, **kw):
        e = {"t": time.time(), "agent": self.name, "kind": kind, **kw}
        self.events.append(e)
        self.on_event(e)

    # ---- context management
    @staticmethod
    def est_tokens(messages) -> int:
        return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4

    def system_prompt(self) -> str:
        parts = [self.system]
        if self.skills:
            parts.append("## Skills available (call load_skill(name) to read one before using it)\n" +
                         "\n".join(f"- {s.name}: {s.description}" for s in self.skills.values()))
        if self.memory is not None:
            notes = self.memory.recall(limit=8)
            if notes:
                parts.append("## Notes from previous work (reviewed)\n" + "\n".join(f"- {n['text']}" for n in notes))
        return "\n\n".join(parts)

    def compact(self, messages):
        """Summarise everything except the system prompt, the task and the last `keep_last` messages."""
        head, middle, tail = messages[:2], messages[2:-self.keep_last], messages[-self.keep_last:]
        # never start the tail with a tool result whose call was compacted away
        while tail and tail[0].get("role") == "tool":
            middle.append(tail.pop(0))
        if not middle:
            return messages
        transcript = "\n".join(f"{m['role']}: {(m.get('content') or json.dumps(m.get('tool_calls', ''), ensure_ascii=False))[:1500]}" for m in middle)
        summary = self.llm.ask("Summarise this agent work log for the agent itself. Keep every concrete fact (ids, IPs, users, times, "
                               "counts, tool results) needed to finish the task; drop chatter.\n\n" + transcript,
                               model=self.summarizer_model, options={"temperature": 0}, tag="compaction")
        self._emit("compaction", before_tokens=self.est_tokens(messages), removed_messages=len(middle))
        new = head + [{"role": "user", "content": f"[Summary of earlier steps]\n{summary}"}] + tail
        self._emit("compaction_done", after_tokens=self.est_tokens(new))
        return new

    # ---- the loop
    def run(self, task: str, format=None) -> RunResult:
        trace = Trace()
        msgs = [{"role": "system", "content": self.system_prompt()}, {"role": "user", "content": task}]
        self._emit("start", task=task[:200])
        stopped = "done"
        try:
            for step in range(self.max_steps):
                if self.est_tokens(msgs) > self.ctx_budget:
                    msgs = self.compact(msgs)
                t = time.time()
                resp = self.llm.chat(msgs, model=self.model, tools=self.reg.schemas(), tag=self.name, think=self.think)
                if self.budget:
                    self.budget.charge_llm(resp)
                trace.add("llm", f"{self.name}#{step}", t, time.time(), prompt_tokens=resp.get("prompt_eval_count") or 0,
                          completion_tokens=resp.get("eval_count") or 0)
                m = resp["message"]
                msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
                calls = m.get("tool_calls") or []
                self._emit("llm", step=step, tool_calls=[c["function"]["name"] for c in calls], ctx_tokens=self.est_tokens(msgs))
                if not calls:
                    break
                for c in calls:
                    fn, args = c["function"]["name"], c["function"].get("arguments") or {}
                    if self.budget:
                        self.budget.charge_tool()
                    t = time.time()
                    out = self.reg.call(fn, args)
                    trace.add("tool", fn, t, time.time(), args=json.dumps(args, ensure_ascii=False)[:300], result_chars=len(out))
                    self._emit("tool", name=fn, args=args, result_preview=out[:200])
                    msgs.append({"role": "tool", "tool_name": fn, "content": out})
            else:
                stopped = "max_steps"
                msgs.append({"role": "user", "content": "You have used all your steps. Give your final answer now."})
        except BudgetExceeded as e:
            stopped = "budget"
            self._emit("budget_exceeded", reason=str(e))
            msgs.append({"role": "user", "content": "Budget exhausted. Give your final answer now with what you have."})
        answer = msgs[-1].get("content", "") if msgs[-1]["role"] == "assistant" else ""
        if format is not None or stopped != "done" or not answer:
            t = time.time()
            js = format.model_json_schema() if hasattr(format, "model_json_schema") else format
            final = self.llm.chat(msgs + ([{"role": "user", "content": "Output the final answer as JSON."}] if format is not None else []),
                                  model=self.model, format=js, tag=self.name + "-final", think=self.think)
            trace.add("llm", "final", t, time.time(), prompt_tokens=final.get("prompt_eval_count") or 0, completion_tokens=final.get("eval_count") or 0)
            answer = final["message"].get("content", "")
            if format is not None:
                try:
                    data = json.loads(answer)
                    answer = format.model_validate(data) if hasattr(format, "model_validate") else data
                except Exception as e:
                    self._emit("invalid_final", error=str(e)[:200])
        self._emit("end", stopped=stopped, **trace.totals())
        return RunResult(answer, msgs, trace, list(self.events), stopped)
