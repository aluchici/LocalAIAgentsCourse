"""labkit - helper library for the 'Building AI Agents on Local LLMs' labs.

    from labkit import CFG, LLM, ES, Bank
"""
import logging as _logging

for _n in ("httpx", "httpcore", "mcp", "uvicorn.access"):
    _logging.getLogger(_n).setLevel(_logging.WARNING)

from .config import CFG, DATA, RESULTS, ROOT, RUNTIME
from .llm import LLM, LLMError
from .es import ES, ESError
from .apis import Bank, APIError
from .tools import tool, Tool, ToolRegistry, Trace, run_agent

__all__ = ["CFG", "DATA", "RESULTS", "ROOT", "RUNTIME", "LLM", "LLMError", "ES", "ESError", "Bank", "APIError",
           "tool", "Tool", "ToolRegistry", "Trace", "run_agent", "check"]


def check(verbose: bool = True) -> dict:
    """Quick health check of every service the labs need."""
    import httpx
    out = {}
    for name, url in [("gateway", CFG.gateway_url + "/gateway/policy"), ("ollama (via gateway)", CFG.gateway_url + "/api/version"),
                      ("elasticsearch mock", CFG.es_url + "/"), ("bank APIs", CFG.bank_url + "/health")]:
        try:
            r = httpx.get(url, timeout=5)
            out[name] = "OK" if r.status_code == 200 else f"HTTP {r.status_code}"
        except Exception as e:
            out[name] = f"DOWN ({type(e).__name__})"
    if verbose:
        for k, v in out.items():
            print(f"  {'✅' if v == 'OK' else '❌'} {k:<22} {v}")
        if any(v != "OK" for v in out.values()):
            print("\n  -> start services:  python scripts/start_services.py   and Ollama:  ollama serve")
    return out
