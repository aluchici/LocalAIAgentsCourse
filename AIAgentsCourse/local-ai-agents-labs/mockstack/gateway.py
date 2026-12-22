"""The course LLM gateway (port 4000) - every model call in the labs goes through it.

It is a thin reverse proxy in front of Ollama (default http://localhost:11434) that adds
what a bank needs around LLM calls:

  * usage logging   -> data/runtime/gateway_usage.jsonl  (user, app, model, tokens, latency, status)
  * privacy         -> prompts are logged as a hash (default), redacted text, full text, or not at all
  * policy          -> per-user rate limit, model allow-list, max prompt size, blocked users
  * one URL for both APIs:
        Ollama native  : /api/chat, /api/generate, /api/embed, /api/tags, /api/ps, /api/show, /api/pull, /api/version
        OpenAI-compat. : /v1/chat/completions, /v1/embeddings, /v1/models   (LangChain, deepagents, any OpenAI SDK)
  * admin           -> GET/PUT /gateway/policy, GET /gateway/usage, GET /gateway/stats

Callers identify themselves with headers  X-User  and  X-App  (labkit does this for you).

Why build our own instead of using a gateway product? To see exactly what such a gateway does,
and because the gateway is itself part of the AI supply chain (see module 3.4: the
March 2026 LiteLLM PyPI compromise).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

ROOT = Path(os.environ.get("LAB_ROOT", Path(__file__).resolve().parents[1]))
RUNTIME = ROOT / "data" / "runtime"
LOG = RUNTIME / "gateway_usage.jsonl"
POLICY_FILE = RUNTIME / "gateway_policy.json"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
UTC = timezone.utc

DEFAULT_POLICY = {
    "rate_limit_per_minute": 0,       # 0 = unlimited (per user+app)
    "model_allowlist": [],            # empty = all models allowed
    "max_prompt_chars": 0,            # 0 = unlimited
    "log_prompts": "hash",            # none | hash | redacted | full
    "blocked_users": [],
}

REDACT = [
    (re.compile(r"\bRO\d{2}[A-Z]{4}[0-9A-Z]{16}\b"), "<IBAN>"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "<CARD_OR_ID>"),
    (re.compile(r"\b[1-8]\d{12}\b"), "<CNP>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<EMAIL>"),
    (re.compile(r"(?:\+40|0)\s?7\d{1,2}[\s.-]?\d{3}[\s.-]?\d{3}"), "<PHONE>"),
    (re.compile(r"\b(?:sk|pk|api|key|token)[-_][A-Za-z0-9_-]{12,}\b", re.I), "<SECRET>"),
]


def redact(text: str) -> str:
    for rx, repl in REDACT:
        text = rx.sub(repl, text)
    return text


def load_policy():
    if POLICY_FILE.exists():
        try:
            return {**DEFAULT_POLICY, **json.loads(POLICY_FILE.read_text())}
        except json.JSONDecodeError:
            pass
    return dict(DEFAULT_POLICY)


app = FastAPI(title="Lab LLM gateway", version="1.0")
client = httpx.AsyncClient(timeout=httpx.Timeout(900.0, connect=10.0))
WINDOWS: dict[tuple, deque] = defaultdict(deque)


def prompt_text(body: dict) -> str:
    if "messages" in body:
        parts = []
        for m in body["messages"]:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
            parts.append(f"{m.get('role')}: {c or ''}")
        return "\n".join(parts)
    if "prompt" in body:
        return str(body["prompt"])
    if "input" in body:
        return json.dumps(body["input"])[:20000]
    return ""


def check_policy(request: Request, body: dict, policy: dict):
    user = request.headers.get("x-user", "anonymous")
    app_ = request.headers.get("x-app", "unknown")
    model = body.get("model", "")
    if user in policy["blocked_users"]:
        return 403, f"user '{user}' is blocked by gateway policy"
    if policy["model_allowlist"] and model and model not in policy["model_allowlist"] and model.split(":")[0] not in policy["model_allowlist"]:
        return 403, f"model '{model}' is not on the gateway allow-list {policy['model_allowlist']}"
    if policy["max_prompt_chars"] and len(prompt_text(body)) > policy["max_prompt_chars"]:
        return 413, f"prompt is {len(prompt_text(body))} chars; gateway limit is {policy['max_prompt_chars']}"
    lim = policy["rate_limit_per_minute"]
    if lim:
        w = WINDOWS[(user, app_)]
        now = time.time()
        while w and now - w[0] > 60:
            w.popleft()
        if len(w) >= lim:
            return 429, f"rate limit exceeded: {lim} requests/minute for {user}/{app_}"
        w.append(now)
    return None, None


def write_log(rec: dict):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def base_record(request, body, path, policy):
    txt = prompt_text(body)
    rec = {"@timestamp": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
           "user": request.headers.get("x-user", "anonymous"), "app": request.headers.get("x-app", "unknown"),
           "session": request.headers.get("x-session"), "endpoint": path, "model": body.get("model"),
           "prompt_chars": len(txt), "tools_offered": len(body.get("tools") or []), "stream": bool(body.get("stream"))}
    mode = policy.get("log_prompts", "hash")
    if mode == "hash":
        rec["prompt_sha256"] = hashlib.sha256(txt.encode()).hexdigest()[:16]
    elif mode == "redacted":
        rec["prompt_redacted"] = redact(txt)[-2000:]
    elif mode == "full":
        rec["prompt_full"] = txt[-4000:]
    return rec


def usage_from(path: str, data: dict) -> dict:
    if path.startswith("/v1/"):
        u = data.get("usage") or {}
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "tool_calls": len(msg.get("tool_calls") or [])}
    out = {"prompt_tokens": data.get("prompt_eval_count"), "completion_tokens": data.get("eval_count")}
    if data.get("total_duration"):
        out["ollama_total_ms"] = round(data["total_duration"] / 1e6, 1)
        out["ollama_load_ms"] = round(data.get("load_duration", 0) / 1e6, 1)
        out["prompt_eval_ms"] = round(data.get("prompt_eval_duration", 0) / 1e6, 1)
        out["eval_ms"] = round(data.get("eval_duration", 0) / 1e6, 1)
    if "message" in data:
        out["tool_calls"] = len(data["message"].get("tool_calls") or [])
    if "embeddings" in data:
        out["embeddings"] = len(data["embeddings"])
    return out


async def forward(request: Request, path: str):
    raw = await request.body()
    try:
        body = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        body = {}
    policy = load_policy()
    is_inference = path in ("/api/chat", "/api/generate", "/api/embed", "/api/embeddings", "/v1/chat/completions", "/v1/embeddings", "/v1/completions")
    rec = base_record(request, body, path, policy) if is_inference else None
    if is_inference:
        status, msg = check_policy(request, body, policy)
        if status:
            rec.update({"status": status, "latency_ms": 0, "blocked_reason": msg})
            write_log(rec)
            return JSONResponse({"error": msg}, status_code=status)
    t0 = time.time()
    url = OLLAMA + path
    headers = {"content-type": "application/json"}
    stream = bool(body.get("stream", path == "/api/pull"))
    if request.method == "GET":
        r = await client.get(url, params=dict(request.query_params))
        return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))
    if not stream:
        try:
            r = await client.post(url, content=raw, headers=headers)
        except httpx.ConnectError:
            if rec:
                rec.update({"status": 502, "latency_ms": int((time.time() - t0) * 1000), "error": "ollama unreachable"})
                write_log(rec)
            return JSONResponse({"error": f"gateway cannot reach Ollama at {OLLAMA} - is `ollama serve` running?"}, status_code=502)
        if rec:
            rec.update({"status": r.status_code, "latency_ms": int((time.time() - t0) * 1000)})
            try:
                rec.update(usage_from(path, r.json()))
            except Exception:
                pass
            write_log(rec)
        return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))

    async def gen():
        last, first_ms = None, None
        try:
            async with client.stream("POST", url, content=raw, headers=headers) as r:
                async for chunk in r.aiter_lines():
                    if first_ms is None:
                        first_ms = int((time.time() - t0) * 1000)
                    if chunk.strip():
                        last = chunk
                    yield chunk + "\n"
                status = r.status_code
        except httpx.ConnectError:
            status = 502
            yield json.dumps({"error": f"gateway cannot reach Ollama at {OLLAMA}"}) + "\n"
        if rec:
            rec.update({"status": status, "latency_ms": int((time.time() - t0) * 1000), "ttft_ms": first_ms})
            try:
                data = json.loads(last[6:] if last and last.startswith("data: ") else last)
                rec.update({k: v for k, v in usage_from(path, data).items() if v is not None})
            except Exception:
                pass
            write_log(rec)
    media = "text/event-stream" if path.startswith("/v1/") else "application/x-ndjson"
    return StreamingResponse(gen(), media_type=media)


@app.get("/gateway/policy")
def get_policy():
    return load_policy()


@app.put("/gateway/policy")
async def put_policy(request: Request):
    new = {**load_policy(), **(await request.json())}
    RUNTIME.mkdir(parents=True, exist_ok=True)
    POLICY_FILE.write_text(json.dumps(new, indent=2))
    return new


@app.delete("/gateway/policy")
def reset_policy():
    POLICY_FILE.unlink(missing_ok=True)
    return DEFAULT_POLICY


@app.get("/gateway/usage")
def usage(limit: int = 200, app_name: str | None = None, user: str | None = None):
    if not LOG.exists():
        return {"rows": []}
    rows = [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if (not app_name or r.get("app") == app_name) and (not user or r.get("user") == user)]
    return {"count": len(rows), "rows": rows[-limit:]}


@app.get("/gateway/stats")
def stats():
    if not LOG.exists():
        return {"requests": 0}
    rows = [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines() if x.strip()]
    by = defaultdict(lambda: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0})
    for r in rows:
        k = f"{r.get('app')}|{r.get('model')}"
        by[k]["requests"] += 1
        by[k]["prompt_tokens"] += r.get("prompt_tokens") or 0
        by[k]["completion_tokens"] += r.get("completion_tokens") or 0
        by[k]["errors"] += int((r.get("status") or 200) >= 400)
    return {"requests": len(rows), "by_app_model": by}


@app.get("/health")
async def health():
    try:
        r = await client.get(OLLAMA + "/api/version", timeout=3)
        return {"gateway": "ok", "ollama": r.json()}
    except Exception as e:
        return JSONResponse({"gateway": "ok", "ollama": f"unreachable at {OLLAMA}: {e}"}, status_code=503)


@app.api_route("/api/{rest:path}", methods=["GET", "POST", "DELETE"])
async def native(request: Request, rest: str):
    return await forward(request, "/api/" + rest)


@app.api_route("/v1/{rest:path}", methods=["GET", "POST"])
async def openai(request: Request, rest: str):
    return await forward(request, "/v1/" + rest)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("GATEWAY_PORT", 4000)))
