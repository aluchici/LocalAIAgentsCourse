"""Reachability and port checks, sequential and in parallel (module 1.5)."""
from __future__ import annotations

import csv
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .models import CheckResult

try:
    from labkit import DATA_DIR
except ImportError:
    DATA_DIR = Path("data")


def tcp_check(host: str, port: int, timeout: float = 1.5, hostname: str | None = None) -> CheckResult:
    """Try a TCP connection; report success and latency. Never raises."""
    start = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            try:
                banner = s.recv(64).decode(errors="replace").strip()
            except socket.timeout:
                banner = "(no banner)"
        ms = round((time.perf_counter() - start) * 1000, 1)
        return CheckResult(hostname=hostname or host, target=f"{host}:{port}", ok=True, latency_ms=ms, detail=banner)
    except (socket.timeout, TimeoutError):
        return CheckResult(hostname=hostname or host, target=f"{host}:{port}", ok=False, detail="timeout")
    except OSError as e:
        return CheckResult(hostname=hostname or host, target=f"{host}:{port}", ok=False, detail=e.strerror or str(e))


def load_lab_targets(path: str | Path = DATA_DIR / "lab_targets.csv") -> list[dict]:
    return [{**r, "port": int(r["port"])} for r in csv.DictReader(open(path))]


def check_many(targets: list[dict], max_workers: int = 16, timeout: float = 1.5) -> list[CheckResult]:
    """Check many {hostname, host, port} targets in parallel threads; results in input order."""
    results: dict[int, CheckResult] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(tcp_check, t["host"], int(t["port"]), timeout, t.get("hostname")): i
                for i, t in enumerate(targets)}
        for f in as_completed(futs):
            results[futs[f]] = f.result()
    return [results[i] for i in range(len(targets))]
