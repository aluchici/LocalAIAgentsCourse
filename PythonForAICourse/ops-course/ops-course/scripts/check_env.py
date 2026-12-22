#!/usr/bin/env python3
"""Lab readiness check. Run on every participant machine before Day 1.

    python scripts/check_env.py           # everything
    python scripts/check_env.py --day1    # skip LLM / embedding checks

Exit code 0 = ready. Each failure prints what to fix.
"""
from __future__ import annotations

import importlib
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, BAD, WARN = "\033[32m✔\033[0m", "\033[31m✘\033[0m", "\033[33m!\033[0m"
problems = 0


def line(sym, msg, fix=""):
    global problems
    if sym == BAD:
        problems += 1
    print(f" {sym} {msg}" + (f"\n     → {fix}" if fix and sym != OK else ""))


def main() -> int:
    day1_only = "--day1" in sys.argv
    print(f"Python {platform.python_version()} on {platform.system()} ({platform.machine()})")
    if sys.version_info < (3, 12):
        line(BAD, "Python 3.12+ required", "use the course image / venv")
    else:
        line(OK, "Python version")

    pkgs = ["yaml", "requests", "httpx", "pydantic", "fastapi", "uvicorn", "numpy", "pandas", "sklearn",
            "matplotlib", "joblib", "torch", "openai", "langchain", "langchain_openai", "langchain_ollama",
            "langgraph", "mcp", "langchain_mcp_adapters", "nbformat", "labkit", "ops_toolkit"]
    missing = []
    for p in pkgs:
        try:
            importlib.import_module(p)
        except Exception:  # noqa: BLE001
            missing.append(p)
    if missing:
        line(BAD, f"missing packages: {', '.join(missing)}",
             "pip install -r requirements.txt && pip install -e .  (from the course root)")
    else:
        line(OK, f"{len(pkgs)} packages import")

    try:
        import torch

        torch.set_num_threads(max(1, torch.get_num_threads()))
        x = torch.randn(256, 256)
        t0 = time.time()
        for _ in range(20):
            x @ x
        line(OK, f"torch {torch.__version__} CPU matmul ({(time.time() - t0) * 1000:.0f} ms for 20x 256²)")
    except Exception as e:  # noqa: BLE001
        line(BAD, f"torch not usable: {e}")

    data = ROOT / "data" / "inventory" / "inventory.csv"
    line(OK if data.exists() else BAD, "course data present", "python scripts/generate_data.py")
    if not (ROOT / ".env").exists():
        line(WARN, "no .env file: defaults are used", "cp .env.example .env and edit it")

    from labkit import get_settings

    s = get_settings()
    import requests

    try:
        r = requests.get(f"{s.lab_api_url}/health", timeout=3)
        line(OK, f"mock services up at {s.lab_api_url} ({r.json()['devices']} devices)")
    except Exception:  # noqa: BLE001
        line(BAD, f"mock services not reachable at {s.lab_api_url}", "python scripts/start_services.py (separate terminal)")
    try:
        requests.get(f"{s.lab_api_https_url}/health", timeout=3, verify=s.lab_ca_bundle)
        line(OK, "HTTPS mock API verifies against the lab CA")
    except Exception as e:  # noqa: BLE001
        line(WARN, f"HTTPS API check failed: {type(e).__name__}", "only needed for the TLS part of module 1.5")

    if day1_only:
        return report()

    from labkit import describe, get_embedder, get_openai_client, model_name

    print(f"\nLLM: {describe()}")
    try:
        t0 = time.time()
        resp = get_openai_client().chat.completions.create(
            model=model_name(), messages=[{"role": "user", "content": "Reply with the word ready."}], max_tokens=10)
        line(OK, f"LLM answered in {time.time() - t0:.1f}s: {resp.choices[0].message.content!r:.60}")
        if s.llm_provider == "mock":
            line(WARN, "LLM_PROVIDER=mock: rehearsal model only", "set LLM_PROVIDER=ollama or openai for the real course")
    except Exception as e:  # noqa: BLE001
        fix = {"ollama": f"ollama serve; ollama pull {s.ollama_model}",
               "openai": "check OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_CA_BUNDLE",
               "mock": "start the mock services"}.get(s.llm_provider, "")
        line(BAD, f"LLM call failed: {type(e).__name__}: {str(e)[:120]}", fix)
    try:
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            emb = get_embedder()
            v = emb.embed_query("interface errors on uplink")
        if w:
            line(WARN, str(w[0].message)[:140],
                 "pre-cache the model: python scripts/cache_embedding_model.py (needs internet or the mirror once)")
        line(OK, f"embeddings: {type(emb).__name__}, dim {len(v)}")
    except Exception as e:  # noqa: BLE001
        line(BAD, f"embeddings failed: {e}")
    return report()


def report() -> int:
    print("\nREADY" if problems == 0 else f"\n{problems} problem(s) to fix")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
