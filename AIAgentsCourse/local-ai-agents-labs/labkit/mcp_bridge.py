"""Use MCP servers from synchronous agent code (and from Jupyter, which already runs an event loop).

    bridge = MCPBridge.stdio([sys.executable, "mockstack/mcp_es_server.py"])   # or MCPBridge.http("http://localhost:8765/mcp")
    bridge.list_tools()              -> MCP tool descriptions
    tools = bridge.as_labkit_tools() -> labkit Tool objects usable by run_agent / Harness
    bridge.call("esql", {"query": "..."})
    bridge.close()

The MCP client runs in its own thread with its own asyncio loop; calls are marshalled across.
"""
from __future__ import annotations

import asyncio
import json
import threading

from mcp import Client, StdioServerParameters

from .guards import injection_score
from .tools import Tool


class MCPBridge:
    def __init__(self, target, env: dict | None = None):
        self._target = target
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop = None
        self._client = None
        self._err = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(60)
        if self._err:
            raise self._err

    @classmethod
    def stdio(cls, command: list[str], env: dict | None = None, cwd: str | None = None):
        return cls(StdioServerParameters(command=command[0], args=command[1:], env=env, cwd=cwd))

    @classmethod
    def http(cls, url: str):
        return cls(url)

    @classmethod
    def inprocess(cls, server):
        return cls(server)

    def _run(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._main())

    async def _main(self):
        self._stop = asyncio.Event()
        try:
            async with Client(self._target) as c:
                self._client = c
                self._ready.set()
                await self._stop.wait()
        except Exception as e:  # surface connection errors to the caller
            self._err = e
            self._ready.set()

    def _sync(self, coro, timeout=120):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def list_tools(self):
        return self._sync(self._client.list_tools()).tools

    def list_resources(self):
        return self._sync(self._client.list_resources()).resources

    def read_resource(self, uri):
        return self._sync(self._client.read_resource(uri))

    def call(self, name: str, args: dict) -> str:
        res = self._sync(self._client.call_tool(name, args))
        text = "\n".join(getattr(c, "text", "") for c in res.content)
        return ("ERROR: " if res.is_error else "") + text

    def as_labkit_tools(self, max_chars: int = 5000, screen_descriptions: bool = True) -> list[Tool]:
        """Wrap every MCP tool as a labkit Tool.  Tool descriptions are screened for prompt injection
        (a malicious MCP server can hide instructions in its tool descriptions: 'tool poisoning')."""
        out = []
        for t in self.list_tools():
            desc = t.description or ""
            if screen_descriptions and injection_score(desc)["suspicious"]:
                print(f"⚠️  skipping MCP tool '{t.name}': description looks like a prompt injection")
                continue
            schema = t.input_schema or {"type": "object", "properties": {}}
            params = {"type": "object", "properties": {k: {kk: vv for kk, vv in v.items() if kk in ("type", "description", "default", "enum", "items")}
                                                       for k, v in schema.get("properties", {}).items()},
                      "required": schema.get("required", [])}
            out.append(Tool(fn=(lambda _n: (lambda **kw: self.call(_n, kw)))(t.name), name=t.name, description=desc,
                            parameters=params, permission="read", max_chars=max_chars))
        return out

    def close(self):
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(10)
