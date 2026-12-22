"""LLM client used by every lab.  Talks to the course gateway using the Ollama native API.

Why the native API (/api/chat) and not the OpenAI-compatible one?  It returns timing metrics
(prompt_eval_duration, eval_duration, load_duration) that we use to explain cost and speed,
and it exposes `think`, `format` (JSON schema) and `options` (num_ctx, temperature, seed).
The OpenAI-compatible endpoint (/v1) is also available through the gateway for frameworks.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

from .config import CFG


@dataclass
class CallRecord:
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    load_s: float = 0.0
    prompt_eval_s: float = 0.0
    eval_s: float = 0.0
    tool_calls: int = 0
    tag: str = ""


@dataclass
class Usage:
    calls: list = field(default_factory=list)

    def add(self, rec: CallRecord):
        self.calls.append(rec)

    def summary(self) -> dict:
        if not self.calls:
            return {"calls": 0}
        return {"calls": len(self.calls),
                "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
                "completion_tokens": sum(c.completion_tokens for c in self.calls),
                "latency_s": round(sum(c.latency_s for c in self.calls), 2),
                "tool_calls": sum(c.tool_calls for c in self.calls)}

    def reset(self):
        self.calls.clear()

    def df(self):
        import pandas as pd
        return pd.DataFrame([c.__dict__ for c in self.calls])


class LLMError(RuntimeError):
    pass


class LLM:
    """Small, explicit client.  Every lab creates one:  llm = LLM(app="lab-1.4")"""

    def __init__(self, app: str = "labs", user: str | None = None, base_url: str | None = None, timeout: float = 600):
        self.base = (base_url or CFG.gateway_url).rstrip("/")
        self.app, self.user = app, user or CFG.user
        self.http = httpx.Client(timeout=timeout, headers={"X-App": self.app, "X-User": self.user})
        self.usage = Usage()
        self._caps: dict[str, list] = {}

    # ------------------------------------------------------------------ model info
    def capabilities(self, model: str) -> list:
        if model not in self._caps:
            try:
                r = self.http.post(self.base + "/api/show", json={"model": model}).json()
                self._caps[model] = r.get("capabilities") or []
            except Exception:
                self._caps[model] = []
        return self._caps[model]

    def show(self, model: str) -> dict:
        return self.http.post(self.base + "/api/show", json={"model": model}).json()

    def tags(self) -> list:
        return self.http.get(self.base + "/api/tags").json().get("models", [])

    def ps(self) -> list:
        """Models currently loaded in (V)RAM."""
        return self.http.get(self.base + "/api/ps").json().get("models", [])

    def unload(self, model: str | None = None):
        """Free VRAM: unload one model, or every loaded model (before fine-tuning!)."""
        names = [model] if model else [m["name"] for m in self.ps()]
        for n in names:
            self.http.post(self.base + "/api/generate", json={"model": n, "keep_alive": 0})
        return names

    # ------------------------------------------------------------------ core call
    def chat(self, messages: list[dict], model: str | None = None, *, tools: list | None = None, format: Any = None,
             think: bool | str | None = None, options: dict | None = None, keep_alive: str | None = None, tag: str = "",
             session: str | None = None) -> dict:
        """One /api/chat call. Returns the raw Ollama response plus 'latency_s'.
        - tools: list of tool schemas (see labkit.tools)
        - format: "json" or a JSON schema dict (structured output)
        - think: True/False for reasoning models (ignored for models without the 'thinking' capability)
        """
        model = model or CFG.model("main")
        opts = {"num_ctx": CFG.defaults["num_ctx"], "temperature": CFG.defaults["temperature"]}
        opts.update(options or {})
        body = {"model": model, "messages": messages, "stream": False, "options": opts,
                "keep_alive": keep_alive or CFG.defaults["keep_alive"]}
        if tools:
            body["tools"] = tools
        if format is not None:
            body["format"] = format
        if think is None:
            think = CFG.defaults.get("think", False)
        if "thinking" in self.capabilities(model):
            body["think"] = think
        headers = {"X-Session": session} if session else None
        t0 = time.time()
        r = self.http.post(self.base + "/api/chat", json=body, headers=headers)
        dt = time.time() - t0
        if r.status_code != 200:
            raise LLMError(f"{r.status_code}: {r.text[:500]}")
        data = r.json()
        data["latency_s"] = dt
        msg = data.get("message", {})
        self.usage.add(CallRecord(model=model, prompt_tokens=data.get("prompt_eval_count") or 0,
                                  completion_tokens=data.get("eval_count") or 0, latency_s=dt,
                                  load_s=(data.get("load_duration") or 0) / 1e9, prompt_eval_s=(data.get("prompt_eval_duration") or 0) / 1e9,
                                  eval_s=(data.get("eval_duration") or 0) / 1e9, tool_calls=len(msg.get("tool_calls") or []), tag=tag))
        return data

    def ask(self, prompt: str, system: str | None = None, model: str | None = None, **kw) -> str:
        """Single-turn convenience: returns the answer text."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.chat(msgs, model=model, **kw)["message"].get("content", "")

    def json(self, prompt_or_messages, schema, system: str | None = None, model: str | None = None, retries: int = 2, **kw):
        """Structured output. `schema` is a pydantic model class or a JSON-schema dict.
        Returns a pydantic instance (if a class was given) or a dict. Retries with the validation error."""
        is_model = hasattr(schema, "model_json_schema")
        js = schema.model_json_schema() if is_model else schema
        msgs = prompt_or_messages if isinstance(prompt_or_messages, list) else \
            ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt_or_messages}]
        last_err = None
        for _ in range(retries + 1):
            out = self.chat(msgs, model=model, format=js, **kw)
            txt = out["message"].get("content", "")
            try:
                data = json.loads(txt)
                return schema.model_validate(data) if is_model else data
            except Exception as e:  # invalid JSON or schema violation -> tell the model and retry
                last_err = e
                msgs = msgs + [{"role": "assistant", "content": txt},
                               {"role": "user", "content": f"That output was invalid: {str(e)[:300]}. Reply again with valid JSON only."}]
        raise LLMError(f"no valid structured output after {retries + 1} attempts: {last_err}")

    def generate(self, prompt: str, model: str | None = None, raw: bool = False, options: dict | None = None, **kw) -> dict:
        """/api/generate (completion-style). raw=True skips the chat template - useful to see what the model 'really' sees."""
        model = model or CFG.model("main")
        opts = {"num_ctx": CFG.defaults["num_ctx"]}
        opts.update(options or {})
        body = {"model": model, "prompt": prompt, "stream": False, "raw": raw, "options": opts, **kw}
        if "thinking" in self.capabilities(model) and "think" not in kw and not raw:
            body["think"] = CFG.defaults.get("think", False)
        t0 = time.time()
        r = self.http.post(self.base + "/api/generate", json=body)
        if r.status_code != 200:
            raise LLMError(f"{r.status_code}: {r.text[:500]}")
        data = r.json()
        data["latency_s"] = time.time() - t0
        return data

    def stream(self, messages, model=None, options=None, think=None):
        """Yield (kind, text) chunks; kind is 'thinking' or 'content'. Also measures time-to-first-token."""
        model = model or CFG.model("main")
        opts = {"num_ctx": CFG.defaults["num_ctx"]}
        opts.update(options or {})
        body = {"model": model, "messages": messages, "stream": True, "options": opts}
        if "thinking" in self.capabilities(model):
            body["think"] = CFG.defaults.get("think", False) if think is None else think
        with self.http.stream("POST", self.base + "/api/chat", json=body) as r:
            for line in r.iter_lines():
                if not line:
                    continue
                ev = json.loads(line)
                m = ev.get("message", {})
                if m.get("thinking"):
                    yield "thinking", m["thinking"]
                if m.get("content"):
                    yield "content", m["content"]
                if ev.get("done"):
                    yield "done", ev

    # ------------------------------------------------------------------ embeddings
    def embed(self, texts: list[str] | str, model: str | None = None, batch: int = 64, prefix: str = "") -> np.ndarray:
        """Embeddings as a (n, d) float32 array.  nomic-embed-text expects task prefixes:
        'search_document: ' for passages and 'search_query: ' for queries."""
        model = model or CFG.model("embed")
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for i in range(0, len(texts), batch):
            chunk = [prefix + t for t in texts[i:i + batch]]
            r = self.http.post(self.base + "/api/embed", json={"model": model, "input": chunk, "keep_alive": CFG.defaults["keep_alive"]})
            if r.status_code != 200:
                raise LLMError(f"{r.status_code}: {r.text[:300]}")
            out.extend(r.json()["embeddings"])
        return np.asarray(out, dtype=np.float32)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks some models put inline."""
    import re
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
