"""Lab mock services: inventory, ticketing and firewall APIs plus the rehearsal LLM.

Nothing here touches a real system. State lives in memory and resets on restart
(or with POST /api/v1/admin/reset).

Auth: every /api/* call needs ``Authorization: Bearer <token>``.
  LAB_API_TOKEN       read + write
  LAB_READONLY_TOKEN  read only (writes return 403): least privilege demo
The /v1/* rehearsal LLM accepts any token, like a local model server.

Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import ipaddress
import os
import threading
import time
import zlib
from datetime import datetime, timedelta, timezone
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from labkit.config import DATA_DIR, get_settings

from .mock_llm import router as llm_router

app = FastAPI(title="Ops Lab mock services", version="1.0",
              description="Inventory, ticketing and firewall APIs for the course. Synthetic data only.")
app.include_router(llm_router, tags=["rehearsal LLM (OpenAI-compatible)"])

_lock = threading.Lock()
PROTECTED_NETS = [ipaddress.ip_network(n) for n in ("10.10.0.0/22", "10.20.0.0/22")]


# --------------------------------------------------------------------------- state
def _load_state() -> dict:
    inv = pd.read_csv(DATA_DIR / "inventory" / "inventory.csv")
    inv["pci_scope"] = inv["pci_scope"].astype(bool)
    tix = pd.read_csv(DATA_DIR / "tickets" / "incidents.csv").fillna("")
    open_t = tix[tix["status"] == "open"].to_dict(orient="records")
    recent = tix[tix["status"] == "resolved"].tail(40).to_dict(orient="records")
    tickets = {t["ticket_id"]: {**t, "notes": []} for t in recent + open_t}
    inj = DATA_DIR / "injection" / "ticket_with_injection.json"
    if inj.exists():
        import json

        t = json.loads(inj.read_text())
        tickets[t["ticket_id"]] = {**t, "status": "open", "opened_at": "2026-10-18T09:12:00Z",
                                   "resolved_at": "", "assignment_group": "Platform", "notes": []}
    return {"devices": {r["hostname"]: r for r in inv.to_dict(orient="records")},
            "tickets": tickets, "blocks": {}, "audit": [], "seq": {"ticket": 20000000, "block": 1}}


STATE = _load_state()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _audit(actor: str, action: str, target: str, detail: dict | None = None) -> None:
    STATE["audit"].append({"ts": _now(), "actor": actor, "action": action, "target": target,
                           "detail": detail or {}})


# --------------------------------------------------------------------------- auth
def _tokens() -> dict[str, str]:
    s = get_settings()
    return {s.lab_api_token: "rw", os.environ.get("LAB_READONLY_TOKEN", "lab-readonly-change-me"): "ro"}


def auth(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    scope = _tokens().get(authorization.split(" ", 1)[1].strip())
    if not scope:
        raise HTTPException(401, "Invalid token", headers={"WWW-Authenticate": "Bearer"})
    return scope


def write_auth(scope: str = Depends(auth)) -> str:
    if scope != "rw":
        raise HTTPException(403, "This token is read-only")
    return scope


# --------------------------------------------------------------------------- models
class TicketIn(BaseModel):
    hostname: str
    short_description: str = Field(min_length=5, max_length=160)
    description: str = Field(default="", max_length=4000)
    category: Literal["network", "hardware", "security", "capacity", "software", "access"] = "network"
    priority: Literal["P1", "P2", "P3", "P4"] = "P3"
    opened_by: str = "api"


class TicketUpdate(BaseModel):
    status: Literal["open", "in_progress", "resolved", "closed"] | None = None
    note: str | None = Field(default=None, max_length=2000)
    by: str = "api"


class BlockIn(BaseModel):
    ip: str
    reason: str = Field(min_length=5, max_length=300)
    ticket_id: str | None = None
    duration_hours: int = Field(default=24, ge=1, le=168)
    requested_by: str = "api"


class Approval(BaseModel):
    approver: str = Field(min_length=2)


# --------------------------------------------------------------------------- routes
@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok", "time": _now(), "devices": len(STATE["devices"])}


@app.get("/api/v1/devices", tags=["inventory"])
def list_devices(site: str | None = None, role: str | None = None, criticality: str | None = None,
                 limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0), _=Depends(auth)):
    items = [d for d in STATE["devices"].values()
             if (not site or d["site"] == site) and (not role or d["role"] == role)
             and (not criticality or d["criticality"] == criticality)]
    page = items[offset: offset + limit]
    nxt = offset + limit if offset + limit < len(items) else None
    return {"items": page, "total": len(items), "limit": limit, "offset": offset, "next_offset": nxt}


@app.get("/api/v1/devices/{hostname}", tags=["inventory"])
def get_device(hostname: str, _=Depends(auth)):
    d = STATE["devices"].get(hostname.lower().strip())
    if not d:
        raise HTTPException(404, f"Unknown device {hostname}")
    return d


@app.get("/api/v1/devices/{hostname}/status", tags=["inventory"])
def device_status(hostname: str, _=Depends(auth)):
    """Simulated live status. Takes 0.3-1.2 s on purpose (try it sequentially vs in parallel)."""
    d = STATE["devices"].get(hostname.lower().strip())
    if not d:
        raise HTTPException(404, f"Unknown device {hostname}")
    h = zlib.crc32(hostname.encode())
    time.sleep(0.3 + (h % 900) / 1000)
    reachable = (h % 17) != 0
    return {"hostname": hostname, "reachable": reachable,
            "latency_ms": round(1 + (h % 4000) / 100, 2) if reachable else None,
            "cpu_pct": (h % 70) + 5 if reachable else None,
            "uptime_days": (h % 400) if reachable else None, "checked_at": _now()}


@app.get("/api/v1/tickets", tags=["ticketing"])
def list_tickets(status: str | None = None, hostname: str | None = None, category: str | None = None,
                 limit: int = Query(50, ge=1, le=200), _=Depends(auth)):
    items = [t for t in STATE["tickets"].values()
             if (not status or t["status"] == status) and (not hostname or t["hostname"] == hostname)
             and (not category or t["category"] == category)]
    items.sort(key=lambda t: t.get("opened_at", ""), reverse=True)
    return {"items": items[:limit], "total": len(items)}


@app.get("/api/v1/tickets/{ticket_id}", tags=["ticketing"])
def get_ticket(ticket_id: str, _=Depends(auth)):
    t = STATE["tickets"].get(ticket_id)
    if not t:
        raise HTTPException(404, f"Unknown ticket {ticket_id}")
    return t


@app.post("/api/v1/tickets", status_code=201, tags=["ticketing"])
def create_ticket(body: TicketIn, _=Depends(write_auth)):
    if body.hostname not in STATE["devices"]:
        raise HTTPException(422, f"Unknown hostname {body.hostname}")
    with _lock:
        STATE["seq"]["ticket"] += 1
        tid = f"INC{STATE['seq']['ticket']}"
        group = {"network": "NetOps", "hardware": "DC Ops", "security": "SOC", "capacity": "Capacity",
                 "software": "Platform", "access": "IAM"}[body.category]
        t = {"ticket_id": tid, "opened_at": _now(), "resolved_at": "", "status": "open",
             "assignment_group": group, "notes": [], **body.model_dump()}
        STATE["tickets"][tid] = t
        _audit(body.opened_by, "ticket.create", tid, {"hostname": body.hostname, "priority": body.priority})
    return t


@app.patch("/api/v1/tickets/{ticket_id}", tags=["ticketing"])
def update_ticket(ticket_id: str, body: TicketUpdate, _=Depends(write_auth)):
    with _lock:
        t = STATE["tickets"].get(ticket_id)
        if not t:
            raise HTTPException(404, f"Unknown ticket {ticket_id}")
        if body.status:
            t["status"] = body.status
            if body.status in ("resolved", "closed"):
                t["resolved_at"] = _now()
        if body.note:
            t["notes"].append({"ts": _now(), "by": body.by, "text": body.note})
        _audit(body.by, "ticket.update", ticket_id, body.model_dump(exclude_none=True))
    return t


@app.get("/api/v1/firewall/blocks", tags=["firewall"])
def list_blocks(status: str | None = None, _=Depends(auth)):
    items = [b for b in STATE["blocks"].values() if not status or b["status"] == status]
    return {"items": items, "total": len(items)}


@app.post("/api/v1/firewall/blocks", status_code=202, tags=["firewall"])
def request_block(body: BlockIn, _=Depends(write_auth)):
    """Request a temporary block. It is NOT active until a different person approves it (RB-008)."""
    try:
        ip = ipaddress.ip_address(body.ip.strip())
    except ValueError:
        raise HTTPException(422, f"Not an IP address: {body.ip!r}")
    if any(ip in n for n in PROTECTED_NETS):
        _audit(body.requested_by, "firewall.block.rejected", str(ip), {"reason": "protected management subnet"})
        raise HTTPException(403, f"{ip} is in a protected management subnet; blocking it is not allowed (RB-008)")
    with _lock:
        bid = f"BLK{STATE['seq']['block']:05d}"
        STATE["seq"]["block"] += 1
        b = {"block_id": bid, "ip": str(ip), "reason": body.reason, "ticket_id": body.ticket_id,
             "duration_hours": body.duration_hours, "requested_by": body.requested_by,
             "requested_at": _now(), "status": "pending_approval", "approved_by": None, "expires_at": None,
             "internal": ip.is_private}
        STATE["blocks"][bid] = b
        _audit(body.requested_by, "firewall.block.request", str(ip), {"block_id": bid})
    return b


@app.post("/api/v1/firewall/blocks/{block_id}/approve", tags=["firewall"])
def approve_block(block_id: str, body: Approval, _=Depends(write_auth)):
    with _lock:
        b = STATE["blocks"].get(block_id)
        if not b:
            raise HTTPException(404, f"Unknown block {block_id}")
        if b["status"] != "pending_approval":
            raise HTTPException(409, f"Block is {b['status']}")
        if body.approver == b["requested_by"]:
            raise HTTPException(403, "Four-eyes principle: requester cannot approve their own change")
        b["status"] = "active"
        b["approved_by"] = body.approver
        b["expires_at"] = (datetime.now(timezone.utc) + timedelta(hours=b["duration_hours"])).strftime("%Y-%m-%dT%H:%M:%SZ")
        _audit(body.approver, "firewall.block.approve", b["ip"], {"block_id": block_id})
    return b


@app.get("/api/v1/audit", tags=["meta"])
def audit_log(limit: int = Query(100, ge=1, le=1000), _=Depends(auth)):
    return {"items": STATE["audit"][-limit:], "total": len(STATE["audit"])}


@app.post("/api/v1/admin/reset", tags=["meta"])
def reset(_=Depends(write_auth)):
    global STATE
    with _lock:
        STATE = _load_state()
    return {"status": "reset"}
