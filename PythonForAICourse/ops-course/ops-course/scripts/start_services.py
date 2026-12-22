#!/usr/bin/env python3
"""Start everything the labs talk to, in one process:

* HTTP  API + rehearsal LLM   http://localhost:8000   (docs at /docs)
* HTTPS API (lab CA)          https://localhost:8443
* simulated device ports      127.0.0.1:2201-2224     (see data/lab_targets.csv)

    python scripts/start_services.py            # foreground, Ctrl+C to stop
    python scripts/start_services.py --no-tls   # HTTP only
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402


async def device_listener(port: int, slow: bool) -> None:
    async def handle(reader, writer):
        if slow:
            await asyncio.sleep(2.0)
        writer.write(b"SSH-2.0-LabSim_1.0\r\n")
        try:
            await writer.drain()
            await asyncio.wait_for(reader.read(100), timeout=1)
        except Exception:
            pass
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", port)
    async with server:
        await server.serve_forever()


def run_device_ports() -> list[int]:
    targets = list(csv.DictReader(open(ROOT / "data" / "lab_targets.csv")))
    live = [(int(t["port"]), t["state"] == "slow") for t in targets if t["state"] != "down"]

    def runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.gather(*(device_listener(p, s) for p, s in live)))

    threading.Thread(target=runner, daemon=True).start()
    return [p for p, _ in live]


def serve(port: int, ssl: bool) -> uvicorn.Server:
    kw = {}
    if ssl:
        kw = dict(ssl_certfile=str(ROOT / "certs" / "server.pem"), ssl_keyfile=str(ROOT / "certs" / "server-key.pem"))
    cfg = uvicorn.Config("mock_services.app:app", host="127.0.0.1", port=port, log_level="warning", **kw)
    return uvicorn.Server(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tls", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tls-port", type=int, default=8443)
    args = ap.parse_args()

    if not (ROOT / "data" / "inventory" / "inventory.csv").exists():
        print("No data yet: running scripts/generate_data.py first")
        import runpy

        runpy.run_path(str(ROOT / "scripts" / "generate_data.py"), run_name="__main__")
    ports = run_device_ports()
    print(f"Simulated device ports listening: {len(ports)} (127.0.0.1:{min(ports)}-{max(ports)})")

    servers = [serve(args.port, False)]
    if not args.no_tls:
        from make_certs import main as make_certs  # type: ignore

        make_certs()
        servers.append(serve(args.tls_port, True))
    for s in servers[1:]:
        threading.Thread(target=s.run, daemon=True).start()
    print(f"API + rehearsal LLM: http://localhost:{args.port}  (docs: /docs)")
    if not args.no_tls:
        print(f"HTTPS API:          https://localhost:{args.tls_port}  (CA: certs/lab-ca.pem)")
    print("Ctrl+C to stop.")
    servers[0].run()


if __name__ == "__main__":
    main()
