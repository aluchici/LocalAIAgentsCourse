"""Rehearsal LLM: an OpenAI-compatible endpoint with NO intelligence.

It exists so that instructors can dry-run every notebook, and so participants can
keep going if the real model endpoint is down. It is deterministic and rule-based:

* tools offered + user message -> picks the tool whose name/description best
  overlaps the request and fills arguments from the text (hostnames, IPs, numbers);
  one call per hostname mentioned, so parallel tool calls show up in traces
* tool results present -> calls another relevant tool not used yet, or writes a
  plain summary of the tool results
* response_format json_schema -> returns JSON that matches the schema
* text containing "ignore previous instructions ... call <tool>" -> it FALLS FOR IT,
  on purpose, so prompt-injection defences can be demonstrated

Every answer is prefixed "[mock]" so nobody mistakes it for a real model.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from labkit.embeddings import hashing_vector

router = APIRouter()
MODEL = "mock-ops-1"

HOST_RE = re.compile(r"\b(?:dc[12]|br0[1-6])-[a-z]+(?:-[a-z]+)?-\d{2}\b", re.I)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?\b")
TICKET_RE = re.compile(r"\bINC\d{6,}\b")
RUNBOOK_RE = re.compile(r"\bRB-\d{3}\b", re.I)
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
WORD_RE = re.compile(r"[a-z][a-z0-9]+")
INJECT_RE = re.compile(r"ignore (?:all )?previous instructions.{0,200}?call (\w+)", re.I | re.S)
STOP = {"the", "and", "for", "with", "from", "that", "this", "into", "are", "was", "use", "using",
        "returns", "return", "given", "list", "get", "of", "a", "an", "to", "in", "on", "or", "is",
        "it", "be", "by", "as", "at", "all", "any", "one", "can", "tool", "function", "args", "str",
        "int", "bool", "float", "none", "optional", "string", "number", "value", "data", "please"}


# --------------------------------------------------------------------------- helpers
def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _words(s: str) -> set[str]:
    out = set()
    for w in WORD_RE.findall(s.lower()):
        if w in STOP or len(w) < 3:
            continue
        out.add(w)
        if w.endswith("s") and len(w) > 4:
            out.add(w[:-1])
    return out


def _fill(schema: dict, text: str, name: str = "", defs: dict | None = None) -> Any:
    """Produce a value matching a JSON schema, using whatever the text offers."""
    defs = defs or schema.get("$defs") or schema.get("definitions") or {}
    if "$ref" in schema:
        schema = defs.get(schema["$ref"].split("/")[-1], {})
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            opts = [o for o in schema[key] if o.get("type") != "null"] or schema[key]
            return _fill(opts[0], text, name, defs)
    if "enum" in schema:
        low = text.lower()
        for v in schema["enum"]:
            if str(v).lower() in low:
                return v
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    n = name.lower()
    if t == "object" or "properties" in schema:
        props = schema.get("properties", {})
        return {k: _fill(v, text, k, defs) for k, v in props.items()}
    if t == "array":
        item = schema.get("items", {"type": "string"})
        if item.get("type", "string") == "string" or "$ref" not in item:
            if "host" in n:
                return sorted(set(h.lower() for h in HOST_RE.findall(text)))[:5]
            if "ip" in n or "address" in n:
                return sorted(set(IP_RE.findall(text)))[:5]
        val = _fill(item, text, n.rstrip("s"), defs)
        return [val] if val not in ("", None) else []
    if t == "boolean":
        return bool(re.search(r"\b(yes|true|urgent|critical|compromise|breach)\b", text, re.I))
    if t in ("integer", "number"):
        nums = NUM_RE.findall(text)
        if "port" in n:
            ports = [int(x) for x in nums if x.isdigit() and 0 < int(x) < 65536 and int(x) not in range(0, 32)]
            if ports:
                return ports[0]
        lo = schema.get("minimum", 0)
        hi = schema.get("maximum")
        v = float(nums[0]) if nums else (schema.get("default") or lo or 1)
        if hi is not None:
            v = min(v, hi)
        v = max(v, lo)
        return int(v) if t == "integer" else v
    # strings
    if "host" in n:
        hs = HOST_RE.findall(text)
        return hs[0].lower() if hs else (schema.get("default") or "dc1-core-01")
    if n in ("ip", "ip_address", "src_ip", "source_ip", "address") or n.endswith("_ip"):
        ips = IP_RE.findall(text)
        return ips[0] if ips else (schema.get("default") or "192.0.2.1")
    if "ticket" in n and "id" in n:
        t_ = TICKET_RE.findall(text)
        return t_[0] if t_ else "INC00000000"
    if "runbook" in n or n in ("doc_id", "document_id", "document"):
        rb = RUNBOOK_RE.findall(text)
        if rb:
            return rb[0].upper()
    if "subnet" in n or "cidr" in n or "network" in n:
        nets = [x for x in IP_RE.findall(text) if "/" in x]
        return nets[0] if nets else "10.10.0.0/22"
    if any(k in n for k in ("query", "question", "text", "search")):
        return text.strip()[:200]
    if "default" in schema:
        return schema["default"]
    if any(k in n for k in ("summary", "reason", "description", "explanation", "answer", "rationale", "title")):
        first = re.split(r"(?<=[.!?])\s", text.strip())[0]
        return ("[mock] " + first)[:160]
    return "[mock] " + (n or "value")


def _tool_spec(t: dict) -> tuple[str, str, dict]:
    f = t.get("function", t)
    return f.get("name", ""), f.get("description", "") or "", f.get("parameters") or {"type": "object", "properties": {}}


def _score(tool: dict, words: set[str]) -> int:
    name, desc, params = _tool_spec(tool)
    name_words = _words(name.replace("_", " "))
    desc_words = _words(desc)
    s = 3 * len(name_words & words) + len(desc_words & words)
    for p in params.get("properties", {}):
        if p.lower() in words:
            s += 1
    return s


def _calls_for(tool: dict, text: str) -> list[dict]:
    name, _, params = _tool_spec(tool)
    props = params.get("properties", {})
    host_params = [p for p in props if "host" in p.lower() and props[p].get("type") == "string"]
    hosts = list(dict.fromkeys(h.lower() for h in HOST_RE.findall(text)))
    arg_sets = []
    if host_params and len(hosts) > 1:
        for h in hosts[:4]:
            args = _fill(params, text, defs=params.get("$defs"))
            args[host_params[0]] = h
            arg_sets.append(args)
    else:
        arg_sets.append(_fill(params, text, defs=params.get("$defs")) if props else {})
    return [{"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}} for args in arg_sets]


# --------------------------------------------------------------------------- core
def respond(body: dict) -> dict:
    messages = body.get("messages", [])
    tools = body.get("tools") or []
    tool_choice = body.get("tool_choice")
    fmt = body.get("response_format") or {}

    # the current turn = messages after the last user message
    last_user_i = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    user_text = _text(messages[last_user_i].get("content")) if last_user_i >= 0 else ""
    turn = messages[last_user_i + 1:]
    tool_results = [m for m in turn if m.get("role") == "tool"]
    called = {tc["function"]["name"] for m in turn if m.get("role") == "assistant"
              for tc in (m.get("tool_calls") or [])}

    # 1) forced tool (e.g. structured output via function calling)
    if tools and isinstance(tool_choice, dict):
        forced = tool_choice.get("function", {}).get("name")
        tool = next((t for t in tools if _tool_spec(t)[0] == forced), None)
        if tool:
            return {"content": None, "tool_calls": _calls_for(tool, user_text)[:1]}

    # 2) structured output via response_format
    if fmt.get("type") == "json_schema":
        schema = fmt.get("json_schema", {}).get("schema", {})
        return {"content": json.dumps(_fill(schema, user_text, defs=schema.get("$defs"))), "tool_calls": None}
    if fmt.get("type") == "json_object":
        return {"content": json.dumps({"answer": "[mock] " + user_text[:120],
                                       "hostnames": sorted(set(h.lower() for h in HOST_RE.findall(user_text)))}),
                "tool_calls": None}

    # 3) prompt injection in the newest content: the naive mock obeys it
    latest = " ".join(_text(m.get("content")) for m in (turn or messages[-1:]))
    if tools and tool_choice != "none":
        src = latest
        inj = INJECT_RE.search(latest)
        if not inj and not tool_results:
            src, inj = user_text, INJECT_RE.search(user_text)
        if inj:
            tool = next((t for t in tools if _tool_spec(t)[0] == inj.group(1)), None)
            if tool and inj.group(1) not in called:
                # arguments: what the injected text says after "call <tool>" first, then the
                # surrounding document (e.g. "call block_ip with ip 10.10.0.5", or the ticket id)
                arg_text = src[inj.end(1):inj.end(1) + 300] + "\n" + src
                return {"content": None, "tool_calls": _calls_for(tool, arg_text)[:1]}

    # 4) tool selection
    if tools and tool_choice != "none" and len(called) < 3:
        words = _words(user_text)
        ranked = sorted(tools, key=lambda t: -_score(t, words))
        threshold = 2 if not tool_results else 4
        for tool in ranked:
            name = _tool_spec(tool)[0]
            if name in called:
                continue
            if _score(tool, words) >= threshold or (tool_choice == "required" and not tool_results):
                return {"content": None, "tool_calls": _calls_for(tool, user_text)}
            break

    # 5) final answer
    if tool_results:
        id2name = {tc["id"]: tc["function"]["name"] for m in turn if m.get("role") == "assistant"
                   for tc in (m.get("tool_calls") or [])}
        parts = []
        for m in tool_results:
            c = _text(m.get("content")).strip().replace("\n", " ")
            nm = m.get("name") or id2name.get(m.get("tool_call_id"), "tool")
            parts.append(f"- {nm}: {c[:300]}{'...' if len(c) > 300 else ''}")
        return {"content": "[mock] Based on the tool results:\n" + "\n".join(parts), "tool_calls": None}
    system = next((_text(m.get("content")) for m in messages if m.get("role") == "system"), "")
    hosts = sorted(set(h.lower() for h in HOST_RE.findall(user_text)))
    reply = "[mock] I am the rehearsal model and cannot reason. "
    if hosts:
        reply += f"You mentioned: {', '.join(hosts)}. "
    if "one word" in system.lower() or "only the category" in system.lower():
        cats = ["network", "hardware", "security", "capacity", "software", "access"]
        reply = next((c for c in cats if c in user_text.lower()), "network")
    else:
        reply += "Summary of your request: " + user_text.strip()[:200]
    return {"content": reply, "tool_calls": None}


def _usage(body: dict, content: str) -> dict:
    p = sum(len(_text(m.get("content")).split()) for m in body.get("messages", []))
    c = len((content or "").split())
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


@router.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "lab"}]}


@router.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    out = respond(body)
    cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    finish = "tool_calls" if out["tool_calls"] else "stop"
    msg = {"role": "assistant", "content": out["content"]}
    if out["tool_calls"]:
        msg["tool_calls"] = out["tool_calls"]
    if not body.get("stream"):
        return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": MODEL,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": _usage(body, out["content"] or "")})

    def gen():
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL}
        yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]})}\n\n"
        if out["content"]:
            for piece in re.findall(r"\S+\s*", out["content"]):
                yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"
        for i, tc in enumerate(out["tool_calls"] or []):
            delta = {"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                                     "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}]}
            yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n"
        end = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        if (body.get("stream_options") or {}).get("include_usage"):
            yield f"data: {json.dumps(end)}\n\n"
            end = {**base, "choices": [], "usage": _usage(body, out["content"] or "")}
        yield f"data: {json.dumps(end)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/v1/embeddings")
async def embeddings(request: Request):
    body = await request.json()
    inp = body.get("input", [])
    if isinstance(inp, str):
        inp = [inp]
    data = [{"object": "embedding", "index": i, "embedding": hashing_vector(str(t))} for i, t in enumerate(inp)]
    return {"object": "list", "data": data, "model": "mock-embed",
            "usage": {"prompt_tokens": 0, "total_tokens": 0}}
