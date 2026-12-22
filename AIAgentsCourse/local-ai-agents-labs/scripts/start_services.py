#!/usr/bin/env python3
"""Start / stop / check the lab services.

    python scripts/start_services.py            # start mock ES (9200), bank APIs (8100), LLM gateway (4000)
    python scripts/start_services.py --status   # health of everything incl. Ollama and GPU
    python scripts/start_services.py --stop
    python scripts/start_services.py --restart

Logs: data/runtime/logs/<service>.log     PIDs: data/runtime/pids.json
Ollama itself is started separately (`ollama serve`, the desktop app, or the systemd service).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "data" / "runtime"
PIDS = RUNTIME / "pids.json"
SERVICES = {
    "es-mock": ("mockstack.es_mock:app", int(os.environ.get("ES_PORT", 9200)), "/"),
    "bank-apis": ("mockstack.bank_apis:app", int(os.environ.get("BANK_API_PORT", 8100)), "/health"),
    "gateway": ("mockstack.gateway:app", int(os.environ.get("GATEWAY_PORT", 4000)), "/gateway/policy"),
}


def _get(url, timeout=2):
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode()
    except Exception as e:
        return None, str(e)


def start(only=None):
    if not (ROOT / "data" / "generated" / "SUMMARY.json").exists():
        print("Generating data first ...")
        subprocess.run([sys.executable, str(ROOT / "data" / "generate_data.py")], check=True)
    (RUNTIME / "logs").mkdir(parents=True, exist_ok=True)
    pids = json.loads(PIDS.read_text()) if PIDS.exists() else {}
    for name, (target, port, health) in SERVICES.items():
        if only and name not in only:
            continue
        st, _ = _get(f"http://127.0.0.1:{port}{health}")
        if st == 200:
            print(f"  {name:<10} already running on :{port}")
            continue
        log = open(RUNTIME / "logs" / f"{name}.log", "a")
        kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": 0x00000200}
        host = os.environ.get("LAB_BIND_HOST", "127.0.0.1")     # 0.0.0.0 inside a container
        p = subprocess.Popen([sys.executable, "-m", "uvicorn", target, "--host", host, "--port", str(port), "--log-level", "warning"],
                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "LAB_ROOT": str(ROOT)}, **kw)
        pids[name] = p.pid
        print(f"  {name:<10} starting on :{port} (pid {p.pid})")
    PIDS.write_text(json.dumps(pids))
    for name, (target, port, health) in SERVICES.items():
        if only and name not in only:
            continue
        for _ in range(60):
            if _get(f"http://127.0.0.1:{port}{health}")[0] == 200:
                break
            time.sleep(0.5)
        else:
            print(f"  !! {name} did not come up - see data/runtime/logs/{name}.log")
    status()


def stop(only=None):
    if not PIDS.exists():
        print("nothing to stop")
        return
    pids = json.loads(PIDS.read_text())
    for name, pid in list(pids.items()):
        if only and name not in only:
            continue
        pids.pop(name)
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
            else:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            print(f"  stopped {name} (pid {pid})")
        except Exception:
            print(f"  {name} (pid {pid}) was not running")
    PIDS.write_text(json.dumps(pids)) if pids else PIDS.unlink()


def status():
    print("\nService status")
    for name, (_, port, health) in SERVICES.items():
        st, _ = _get(f"http://127.0.0.1:{port}{health}")
        print(f"  {'OK ' if st == 200 else 'DOWN'}  {name:<10} http://localhost:{port}")
    ollama = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    st, body = _get(ollama + "/api/version")
    print(f"  {'OK ' if st == 200 else 'DOWN'}  ollama     {ollama}  {body if st == 200 else '(start with: ollama serve)'}")
    st, body = _get(ollama + "/api/ps")
    if st == 200:
        loaded = json.loads(body).get("models", [])
        for m in loaded:
            print(f"         loaded: {m['name']:<24} VRAM {m.get('size_vram', 0) / 1e9:.1f} GB")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        print(f"  GPU   {out}")
    except Exception:
        print("  GPU   nvidia-smi not available")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--foreground", action="store_true", help="start, then keep running until Ctrl+C / SIGTERM (for containers)")
    a = ap.parse_args()
    if a.stop:
        stop(a.only)
    elif a.status:
        status()
    elif a.restart:
        stop(a.only); time.sleep(1); start(a.only)
    else:
        start(a.only)
        if a.foreground:
            signal.signal(signal.SIGTERM, lambda *_: (stop(), sys.exit(0)))
            try:
                while True:
                    time.sleep(3600)
            except KeyboardInterrupt:
                stop()
