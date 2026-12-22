"""A deliberately small implementation of the Agent2Agent (A2A) protocol shape (module 2.4).

What is implemented (enough to see how A2A works):
  * Agent Card discovery   GET  /.well-known/agent-card.json
  * JSON-RPC 2.0 endpoint  POST /            method "message/send"  -> returns a Task with status + artifacts
                                             method "tasks/get"     -> fetch a task by id
  * Message / Part / Task / Artifact objects with the field names used by the A2A spec.

What is NOT implemented: streaming (message/stream, SSE), push notifications, auth schemes.
For production use the official SDK (`pip install a2a-sdk`) - the wire format is the same idea.

Usage:
    server = make_a2a_app(card, handler)   # handler(text, metadata) -> str | dict
    uvicorn.run(server, port=8301)
    client = A2AClient("http://localhost:8301"); client.card(); client.send("...")
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


def agent_card(name, description, url, skills, version="1.0.0"):
    return {
        "protocolVersion": "0.3.0",
        "name": name,
        "description": description,
        "url": url,
        "version": version,
        "preferredTransport": "JSONRPC",
        "capabilities": {"streaming": False, "pushNotifications": False},
        "defaultInputModes": ["text/plain", "application/json"],
        "defaultOutputModes": ["application/json", "text/plain"],
        "skills": [{"id": s["id"], "name": s["name"], "description": s["description"], "tags": s.get("tags", []),
                    "examples": s.get("examples", [])} for s in skills],
    }


def make_a2a_app(card: dict, handler) -> FastAPI:
    app = FastAPI(title=card["name"])
    tasks: dict[str, dict] = {}

    @app.get("/.well-known/agent-card.json")
    def get_card():
        return card

    @app.post("/")
    async def rpc(request: Request):
        req = await request.json()
        rid, method, params = req.get("id"), req.get("method"), req.get("params", {})
        if method == "message/send":
            msg = params.get("message", {})
            text = "\n".join(p.get("text", "") for p in msg.get("parts", []) if p.get("kind") == "text")
            data_parts = [p.get("data") for p in msg.get("parts", []) if p.get("kind") == "data"]
            task_id = str(uuid.uuid4())
            try:
                result = handler(text, {"data": data_parts, "metadata": msg.get("metadata", {}), "sender": request.headers.get("x-agent-id")})
                if hasattr(result, "__await__"):
                    result = await result
                part = {"kind": "data", "data": result} if isinstance(result, (dict, list)) else {"kind": "text", "text": str(result)}
                task = {"kind": "task", "id": task_id, "contextId": msg.get("contextId") or str(uuid.uuid4()),
                        "status": {"state": "completed", "timestamp": datetime.now(timezone.utc).isoformat()},
                        "artifacts": [{"artifactId": str(uuid.uuid4()), "name": "result", "parts": [part]}],
                        "history": [msg]}
            except Exception as e:  # report failures inside the protocol, not as HTTP 500
                task = {"kind": "task", "id": task_id, "contextId": str(uuid.uuid4()),
                        "status": {"state": "failed", "message": {"role": "agent", "parts": [{"kind": "text", "text": f"{type(e).__name__}: {e}"}]}}}
            tasks[task_id] = task
            return JSONResponse({"jsonrpc": "2.0", "id": rid, "result": task})
        if method == "tasks/get":
            t = tasks.get(params.get("id"))
            if not t:
                return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": -32001, "message": "Task not found"}})
            return JSONResponse({"jsonrpc": "2.0", "id": rid, "result": t})
        return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}})

    return app


class A2AClient:
    def __init__(self, base_url: str, agent_id: str = "lab-client", timeout: float = 600):
        self.base = base_url.rstrip("/")
        self.agent_id = agent_id
        self.http = httpx.Client(timeout=timeout)

    def card(self) -> dict:
        return self.http.get(self.base + "/.well-known/agent-card.json").json()

    def send(self, text: str = "", data: dict | None = None, context_id: str | None = None) -> dict:
        parts = []
        if text:
            parts.append({"kind": "text", "text": text})
        if data is not None:
            parts.append({"kind": "data", "data": data})
        msg = {"role": "user", "parts": parts, "messageId": str(uuid.uuid4()), "kind": "message"}
        if context_id:
            msg["contextId"] = context_id
        req = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "message/send", "params": {"message": msg}}
        r = self.http.post(self.base + "/", json=req, headers={"x-agent-id": self.agent_id}).json()
        if "error" in r:
            raise RuntimeError(r["error"])
        return r["result"]

    @staticmethod
    def result_of(task: dict):
        if task["status"]["state"] != "completed":
            raise RuntimeError(json.dumps(task["status"]))
        part = task["artifacts"][0]["parts"][0]
        return part.get("data", part.get("text"))


def serve_background(app, port: int, host: str = "127.0.0.1"):
    """Run a FastAPI app in a daemon thread (for notebooks). Returns the uvicorn server (call .should_exit = True to stop)."""
    import socket
    import threading
    import time

    import uvicorn
    with socket.socket() as s:
        if s.connect_ex((host, port)) == 0:
            print(f"port {port} already in use - assuming the agent is already running")
            return None
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)
    return server
