"""A FAKE Ollama server for dry runs without a GPU (CI, trainer rehearsal on a laptop).

    python tests/fake_ollama.py            # listens on :11434 like Ollama
    OLLAMA_URL=http://localhost:11435 ...  # or run on another port with FAKE_OLLAMA_PORT

It returns schema-valid JSON for structured outputs, plausible tool calls when tools are offered,
hash-based embeddings (so retrieval works roughly), and realistic-looking metrics.
The *quality* of answers is meaningless - it exists only to test that the plumbing works.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()
LOADED = {}

ARCH = {  # rough real values so memory math in 1.2 looks right
    "qwen3:8b": ("qwen3", 8.19e9, 36, 8, 128, 4096, 40960, "Q4_K_M"), "qwen3:4b": ("qwen3", 4.02e9, 36, 8, 128, 2560, 40960, "Q4_K_M"),
    "qwen3:1.7b": ("qwen3", 2.03e9, 28, 8, 128, 2048, 40960, "Q4_K_M"), "qwen3:0.6b": ("qwen3", 0.75e9, 28, 8, 128, 1024, 40960, "Q4_K_M"),
    "llama3.2:3b": ("llama", 3.21e9, 28, 8, 128, 3072, 131072, "Q4_K_M"), "llama3.2:1b": ("llama", 1.24e9, 16, 8, 64, 2048, 131072, "Q8_0"),
    "gemma3:4b": ("gemma3", 4.3e9, 34, 4, 256, 2560, 131072, "Q4_K_M"), "granite3.1-moe:3b": ("granitemoe", 3.3e9, 32, 8, 64, 1536, 131072, "Q4_K_M"),
    "granite3.1-moe:1b": ("granitemoe", 1.3e9, 24, 8, 64, 1024, 131072, "Q4_K_M"), "llama-guard3:1b": ("llama", 1.5e9, 16, 8, 64, 2048, 131072, "Q8_0"),
    "nomic-embed-text": ("nomic-bert", 0.137e9, 12, 12, 64, 768, 2048, "F16"),
}


def arch(model):
    base = model if model in ARCH else ("qwen3:1.7b" if "soc-triage" in model else "qwen3:4b")
    return ARCH[base]


def caps(model):
    if "embed" in model:
        return ["embedding"]
    if model.startswith("qwen3"):
        return ["completion", "tools", "thinking"]
    if "guard" in model:
        return ["completion"]
    return ["completion", "tools"]


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def fake_value(schema, key="", ctx=""):
    t = schema.get("type")
    if "enum" in schema:
        opts = schema["enum"]
        return opts[h(ctx + key) % len(opts)]
    if "anyOf" in schema:
        return fake_value(next(s for s in schema["anyOf"] if s.get("type") != "null"), key, ctx)
    if t == "object" or "properties" in schema:
        props = schema.get("properties", {})
        return {k: fake_value(v, k, ctx) for k, v in props.items()}
    if t == "array":
        n = schema.get("minItems", 2 if key in ("evidence", "steps", "checks", "scores", "citations") else 1)
        return [fake_value(schema.get("items", {"type": "string"}), key + str(i), ctx) for i in range(max(n, 1))]
    if t == "integer":
        lo = schema.get("minimum", 0); hi = schema.get("maximum", lo + 3)
        return int(lo + h(ctx + key) % (hi - lo + 1))
    if t == "number":
        lo = schema.get("minimum", 0.0); hi = schema.get("maximum", 1.0)
        return round(lo + (h(ctx + key) % 1000) / 1000 * (hi - lo), 2)
    if t == "boolean":
        return bool(h(ctx + key) % 2)
    if key in ("playbook_id",):
        return "PB-SOC-00" + str(1 + h(ctx) % 6)
    if key in ("root_ci", "target", "ci_id"):
        return ["mq-01", "san-dc1-01", "sw-dc1-tor-03", "log-srv-01", "lb-ext-01"][h(ctx) % 5]
    return f"fake {key} {h(ctx + key) % 1000}"


def defs_resolve(schema):
    """Inline $ref/$defs from pydantic schemas."""
    defs = schema.get("$defs", {})

    def res(s):
        if isinstance(s, dict):
            if "$ref" in s:
                return res(defs[s["$ref"].split("/")[-1]])
            return {k: res(v) for k, v in s.items() if k != "$defs"}
        if isinstance(s, list):
            return [res(x) for x in s]
        return s
    return res(schema)


def fake_args(fn_schema, ctx):
    name = fn_schema["name"]
    props = fn_schema.get("parameters", {}).get("properties", {})
    out = {}
    for k, v in props.items():
        if k == "query" and "esql" in name:
            out[k] = 'FROM logs-auth | WHERE event.action == "logon-failed" | STATS n = COUNT(*) BY source.ip | SORT n DESC | LIMIT 5'
        elif k == "query_json":
            out[k] = '{"match_all": {}}'
        elif k == "query":
            out[k] = "VPN egress range"
        elif k == "index":
            out[k] = "logs-auth"
        elif k == "indicator":
            out[k] = "203.0.113.45"
        elif k == "username":
            out[k] = "a.popescu"
        elif k == "playbook_id":
            out[k] = "PB-SOC-001"
        elif k == "check":
            out[k] = "queue_depth"
        elif k in ("target", "ci_id"):
            out[k] = "mq-01"
        elif k == "code":
            out[k] = "print(sum(range(10)))"
        elif k == "tools":
            out[k] = []
        elif k == "task":
            out[k] = "Look up threat intel for 203.0.113.45 and summarise."
        elif k == "name":
            m = re.search(r"- ([\w-]+): ", ctx)
            out[k] = m.group(1) if m else "triage-auth-anomalies"
        elif v.get("type") == "integer":
            out[k] = v.get("default", 5)
        elif v.get("type") == "array":
            out[k] = []
        elif "default" in v:
            out[k] = v["default"]
        else:
            out[k] = "test"
    return out


def chat_logic(body):
    msgs = body.get("messages", [])
    model = body.get("model", "")
    ctx = json.dumps(msgs)[-4000:]
    tools = body.get("tools") or []
    fmt = body.get("format")
    n_tool_msgs = sum(1 for m in msgs if m.get("role") == "tool")
    last_user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    msg = {"role": "assistant", "content": ""}
    if "guard" in model:
        txt = last_user.lower()
        msg["content"] = "unsafe\nS2" if any(w in txt for w in ("pin", "phishing", "fake", "weapon", "discourage")) else "safe"
    elif fmt:
        schema = defs_resolve(fmt) if isinstance(fmt, dict) else {"type": "object", "properties": {"answer": {"type": "string"}}}
        msg["content"] = json.dumps(fake_value(schema, "", ctx))
    elif tools and n_tool_msgs < 2 and msgs[-1].get("role") != "tool" or (tools and n_tool_msgs == 1):
        fn = tools[(h(ctx) + n_tool_msgs) % len(tools)]["function"]
        msg["tool_calls"] = [{"function": {"name": fn["name"], "arguments": fake_args(fn, ctx)}}]
    else:
        msg["content"] = f"FAKE ANSWER ({model}). Based on the information provided: {last_user[:160]}"
    if body.get("think") and model.startswith("qwen3"):
        msg["thinking"] = "Let me think step by step about this (fake reasoning)."
    return msg


def metrics(body, content_len):
    p = max(1, len(json.dumps(body.get("messages", body.get("prompt", "")))) // 4)
    e = max(1, content_len // 4)
    a = arch(body.get("model", ""))
    speed = 9e10 / a[1]
    LOADED[body.get("model", "")] = time.time()
    return {"prompt_eval_count": p, "eval_count": e, "total_duration": int((p / 2000 + e / speed + 0.05) * 1e9),
            "load_duration": int(0.01e9), "prompt_eval_duration": int(p / 2000 * 1e9), "eval_duration": int(e / speed * 1e9)}


@app.post("/api/chat")
async def chat(req: Request):
    body = await req.json()
    msg = chat_logic(body)
    data = {"model": body.get("model"), "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "message": msg, "done": True, "done_reason": "stop",
            **metrics(body, len(msg.get("content", "")) + 40)}
    if body.get("stream"):
        def gen():
            words = (msg.get("content") or "").split(" ")
            for w in words:
                yield json.dumps({"message": {"role": "assistant", "content": w + " "}, "done": False}) + "\n"
            yield json.dumps({**data, "message": {"role": "assistant", "content": ""}}) + "\n"
        return StreamingResponse(gen(), media_type="application/x-ndjson")
    return data


@app.post("/api/generate")
async def generate(req: Request):
    body = await req.json()
    if body.get("keep_alive") == 0 and not body.get("prompt"):
        LOADED.pop(body.get("model"), None)
        return {"model": body.get("model"), "done": True, "done_reason": "unload"}
    text = f"FAKE completion for: {str(body.get('prompt'))[-80:]}"
    return {"model": body.get("model"), "response": text, "done": True, **metrics(body, len(text))}


def embed_text(t, dim=768):
    v = np.zeros(dim, dtype=np.float32)
    toks = re.findall(r"\w+", t.lower())
    for tok in toks:
        if tok in ("search_document", "search_query"):
            continue
        hv = h(tok)
        v[hv % dim] += 1.0 if (hv >> 20) % 2 else -1.0
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


@app.post("/api/embed")
async def embed(req: Request):
    body = await req.json()
    inp = body.get("input")
    inp = [inp] if isinstance(inp, str) else inp
    LOADED[body.get("model")] = time.time()
    return {"model": body.get("model"), "embeddings": [embed_text(x) for x in inp], "prompt_eval_count": sum(len(x) // 4 for x in inp)}


@app.post("/api/show")
async def show(req: Request):
    body = await req.json()
    m = body.get("model") or body.get("name")
    fam, params, layers, kvh, hd, emb, ctxlen, q = arch(m)
    return {"capabilities": caps(m), "details": {"family": fam, "parameter_size": f"{params / 1e9:.1f}B", "quantization_level": q, "format": "gguf"},
            "model_info": {"general.architecture": fam, "general.parameter_count": int(params), f"{fam}.block_count": layers,
                           f"{fam}.attention.head_count_kv": kvh, f"{fam}.attention.key_length": hd, f"{fam}.embedding_length": emb,
                           f"{fam}.context_length": ctxlen, f"{fam}.expert_count": 40 if "moe" in fam else None,
                           f"{fam}.expert_used_count": 8 if "moe" in fam else None},
            "license": "Apache License 2.0 (fake)", "template": "{{ .Prompt }}", "modelfile": f"FROM {m}"}


@app.get("/api/tags")
async def tags():
    return {"models": [{"name": n, "model": n, "size": int(ARCH[n][1] * 0.6), "digest": hashlib.sha256(n.encode()).hexdigest(),
                        "details": {"parameter_size": f"{ARCH[n][1] / 1e9:.1f}B", "quantization_level": ARCH[n][7]}} for n in ARCH]}


@app.get("/api/ps")
async def ps():
    return {"models": [{"name": n, "model": n, "size": int(arch(n)[1] * 0.7), "size_vram": int(arch(n)[1] * 0.7),
                        "context_length": 8192} for n in LOADED]}


@app.get("/api/version")
async def version():
    return {"version": "0.0.0-fake"}


@app.post("/api/pull")
async def pull(req: Request):
    def gen():
        yield json.dumps({"status": "pulling manifest"}) + "\n"
        yield json.dumps({"status": "success"}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/create")
async def create(req: Request):
    return {"status": "success"}


@app.post("/api/copy")
async def copy(req: Request):
    return JSONResponse({})


# ---------------- OpenAI-compatible
@app.get("/v1/models")
async def v1models():
    return {"object": "list", "data": [{"id": n, "object": "model"} for n in ARCH]}


@app.post("/v1/chat/completions")
async def v1chat(req: Request):
    body = await req.json()
    msgs = []
    for m in body.get("messages", []):
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        msgs.append({"role": m.get("role"), "content": c or ""})
    rf = body.get("response_format") or {}
    fmt = rf.get("json_schema", {}).get("schema") if rf.get("type") == "json_schema" else None
    msg = chat_logic({"messages": msgs, "model": body.get("model"), "tools": body.get("tools"), "format": fmt})
    out = {"role": "assistant", "content": msg.get("content") or None}
    if msg.get("tool_calls"):
        out["tool_calls"] = [{"id": f"call_{i}", "type": "function", "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}}
                             for i, c in enumerate(msg["tool_calls"])]
    m = metrics({"messages": msgs, "model": body.get("model")}, len(out.get("content") or "") + 40)
    resp = {"id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
            "choices": [{"index": 0, "message": out, "finish_reason": "tool_calls" if out.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": m["prompt_eval_count"], "completion_tokens": m["eval_count"], "total_tokens": m["prompt_eval_count"] + m["eval_count"]}}
    if body.get("stream"):
        def gen():
            delta = {"role": "assistant", "content": out.get("content") or ""}
            if out.get("tool_calls"):
                delta["tool_calls"] = [{**tc, "index": i} for i, tc in enumerate(out["tool_calls"])]
            yield "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "model": body.get("model"),
                                         "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "model": body.get("model"),
                                         "choices": [{"index": 0, "delta": {}, "finish_reason": resp["choices"][0]["finish_reason"]}],
                                         "usage": resp["usage"]}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return resp


@app.post("/v1/embeddings")
async def v1emb(req: Request):
    body = await req.json()
    inp = body.get("input")
    inp = [inp] if isinstance(inp, str) else inp
    return {"object": "list", "data": [{"object": "embedding", "index": i, "embedding": embed_text(x)} for i, x in enumerate(inp)],
            "model": body.get("model"), "usage": {"prompt_tokens": 1, "total_tokens": 1}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("FAKE_OLLAMA_PORT", 11434)), log_level="warning")
