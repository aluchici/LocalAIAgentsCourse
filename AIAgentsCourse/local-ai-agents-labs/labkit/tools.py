"""Tools for agents: turn Python functions into tool schemas, run them safely, trace everything.

    @tool(permission="read")
    def esql(query: str) -> str:
        '''Run a read-only ES|QL query. ...'''

    reg = ToolRegistry([esql, ti_lookup])
    reg.schemas()            -> list of JSON schemas for the model
    reg.call("esql", {...})  -> string result (errors are returned as text, never raised)
    run_agent(llm, messages, reg, ...) -> final text + Trace
"""
from __future__ import annotations

import inspect
import json
import time
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, get_args, get_origin

PY2JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _schema_for(tp) -> dict:
    origin = get_origin(tp)
    if origin is Literal:
        return {"type": "string", "enum": list(get_args(tp))}
    if origin in (list, typing.List):
        args = get_args(tp)
        return {"type": "array", "items": _schema_for(args[0]) if args else {}}
    if origin in (dict, typing.Dict):
        return {"type": "object"}
    if origin is typing.Union or str(origin) == "types.UnionType":
        args = [a for a in get_args(tp) if a is not type(None)]
        return _schema_for(args[0]) if args else {"type": "string"}
    return {"type": PY2JSON.get(tp, "string")}


def _parse_doc(doc: str):
    """First paragraph = description; lines like 'name: text' under 'Args:' = parameter docs."""
    desc, params, in_args = [], {}, False
    for line in (doc or "").strip().splitlines():
        s = line.strip()
        if s.lower().startswith("args:"):
            in_args = True
            continue
        if in_args and ":" in s:
            k, v = s.split(":", 1)
            params[k.strip()] = v.strip()
        elif not in_args:
            desc.append(s)
    return " ".join(x for x in desc if x).strip(), params


@dataclass
class Tool:
    fn: Callable
    name: str
    description: str
    parameters: dict
    permission: str = "read"          # read | write | approval
    max_chars: int = 4000

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def __call__(self, *a, **kw):
        return self.fn(*a, **kw)


def tool(fn=None, *, name=None, permission="read", max_chars=4000):
    """Decorator: build a tool schema from type hints + docstring."""
    def wrap(f):
        desc, pdocs = _parse_doc(f.__doc__)
        sig = inspect.signature(f)
        hints = typing.get_type_hints(f)
        props, required = {}, []
        for p in sig.parameters.values():
            sch = _schema_for(hints.get(p.name, str))
            if p.name in pdocs:
                sch["description"] = pdocs[p.name]
            if p.default is inspect.Parameter.empty:
                required.append(p.name)
            else:
                sch["default"] = p.default
            props[p.name] = sch
        return Tool(fn=f, name=name or f.__name__, description=desc, permission=permission, max_chars=max_chars,
                    parameters={"type": "object", "properties": props, "required": required})
    return wrap(fn) if fn else wrap


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + f"\n...[truncated {len(text) - n} chars]"


class ToolRegistry:
    def __init__(self, tools: list[Tool] = (), approver: Callable[[str, dict], bool] | None = None):
        self.tools = {t.name: t for t in tools}
        self.approver = approver   # called for permission='approval' tools; return True to allow

    def add(self, t: Tool):
        self.tools[t.name] = t

    def schemas(self, names: list[str] | None = None) -> list[dict]:
        return [t.schema() for n, t in self.tools.items() if names is None or n in names]

    def call(self, name: str, args: dict) -> str:
        t = self.tools.get(name)
        if t is None:
            return f"ERROR: unknown tool '{name}'. Available tools: {list(self.tools)}"
        if t.permission == "approval":
            if not self.approver or not self.approver(name, args):
                return f"DENIED: '{name}' requires human approval and was not approved."
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return f"ERROR: arguments for {name} are not valid JSON"
        allowed = set(t.parameters["properties"])
        unknown = set(args) - allowed
        if unknown:
            args = {k: v for k, v in args.items() if k in allowed}
        missing = [p for p in t.parameters["required"] if p not in args]
        if missing:
            return f"ERROR: missing required argument(s) {missing} for {name}"
        try:
            out = t.fn(**args)
        except Exception as e:  # tools never crash the agent: the error goes back to the model
            return f"ERROR: {type(e).__name__}: {e}"
        if not isinstance(out, str):
            out = json.dumps(out, ensure_ascii=False, default=str)
        return clip(out, t.max_chars)


# --------------------------------------------------------------------------- tracing
@dataclass
class Step:
    kind: str                 # llm | tool
    name: str
    start: float
    end: float
    detail: dict = field(default_factory=dict)


@dataclass
class Trace:
    steps: list = field(default_factory=list)
    t0: float = field(default_factory=time.time)

    def add(self, kind, name, start, end, **detail):
        self.steps.append(Step(kind, name, start - self.t0, end - self.t0, detail))

    def tools_called(self) -> list[str]:
        return [s.name for s in self.steps if s.kind == "tool"]

    def df(self):
        import pandas as pd
        return pd.DataFrame([{"kind": s.kind, "name": s.name, "start": s.start, "end": s.end, "dur": s.end - s.start, **s.detail} for s in self.steps])

    def totals(self) -> dict:
        llm = [s for s in self.steps if s.kind == "llm"]
        return {"llm_calls": len(llm), "tool_calls": sum(1 for s in self.steps if s.kind == "tool"),
                "prompt_tokens": sum(s.detail.get("prompt_tokens", 0) for s in llm),
                "completion_tokens": sum(s.detail.get("completion_tokens", 0) for s in llm),
                "wall_s": round(max((s.end for s in self.steps), default=0), 2)}


def run_agent(llm, messages: list[dict], registry: ToolRegistry, model: str | None = None, max_steps: int = 8,
              format: Any = None, verbose: bool = True, trace: Trace | None = None, think=None, tag="agent"):
    """The classic agent loop:  model -> (tool calls -> results)* -> final answer.
    Returns (final_message_content, messages, trace).  If `format` is given, the final answer is
    requested as structured output once the model stops calling tools."""
    trace = trace or Trace()
    msgs = list(messages)
    for step in range(max_steps):
        t = time.time()
        resp = llm.chat(msgs, model=model, tools=registry.schemas(), think=think, tag=tag)
        m = resp["message"]
        trace.add("llm", f"llm#{step}", t, time.time(), prompt_tokens=resp.get("prompt_eval_count") or 0,
                  completion_tokens=resp.get("eval_count") or 0)
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
        calls = m.get("tool_calls") or []
        if not calls:
            break
        for c in calls:
            fn = c["function"]["name"]
            args = c["function"].get("arguments") or {}
            t = time.time()
            out = registry.call(fn, args)
            trace.add("tool", fn, t, time.time(), args=json.dumps(args, ensure_ascii=False)[:300], result_chars=len(out))
            if verbose:
                print(f"  🔧 {fn}({json.dumps(args, ensure_ascii=False)[:160]}) -> {len(out)} chars")
            msgs.append({"role": "tool", "tool_name": fn, "content": out})
    else:
        msgs.append({"role": "user", "content": "Step limit reached. Give your best final answer now using the evidence gathered."})
    if format is not None:
        t = time.time()
        final = llm.chat(msgs + [{"role": "user", "content": "Now output the final answer as JSON matching the schema."}],
                         model=model, format=format.model_json_schema() if hasattr(format, "model_json_schema") else format, tag=tag + "-final")
        trace.add("llm", "final-json", t, time.time(), prompt_tokens=final.get("prompt_eval_count") or 0,
                  completion_tokens=final.get("eval_count") or 0)
        content = final["message"]["content"]
        try:
            data = json.loads(content)
            content = format.model_validate(data) if hasattr(format, "model_validate") else data
        except Exception:
            pass
        return content, msgs, trace
    return msgs[-1].get("content", ""), msgs, trace
