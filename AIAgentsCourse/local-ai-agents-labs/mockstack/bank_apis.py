"""Mock 'bank tool' APIs (port 8100). Swagger UI at http://localhost:8100/docs

  /itsm        tickets (SOC queue + service desk), comments, status updates      [write = needs approval in labs]
  /change      change requests: list, create, approve (human), execute           [execute requires approval]
  /monitoring  alarms and maintenance windows
  /cmdb        configuration items, relations, upstream/downstream impact
  /diag        READ-ONLY diagnostics with realistic latency (ping, disk_usage, ...)
  /ti          threat-intelligence lookup
  /directory   employee directory
  /admin/reset reset all mutable state (tickets, changes, diagnostics)

All write calls are logged to data/runtime/bank_api_audit.jsonl.
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

ROOT = Path(os.environ.get("LAB_ROOT", Path(__file__).resolve().parents[1]))
GEN = ROOT / "data" / "generated"
RUNTIME = ROOT / "data" / "runtime"
UTC = timezone.utc
LATENCY = float(os.environ.get("DIAG_LATENCY_SCALE", "1.0"))  # set 0 for fast tests


def _load_json(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _load_jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


class State:
    def reset(self):
        self.soc_tickets = {t["ticket_id"]: {**t, "comments": []} for t in _load_jsonl(GEN / "soc" / "tickets.jsonl")}
        self.sd_tickets = {t["ticket_id"]: {**t, "comments": []} for t in _load_jsonl(GEN / "infra" / "service_desk_tickets.jsonl")}
        self.changes = {c["change_id"]: c for c in _load_json(GEN / "itsm" / "changes.json", [])}
        self.cis = {c["ci_id"]: c for c in _load_json(GEN / "infra" / "cmdb_cis.json", [])}
        self.rels = _load_json(GEN / "infra" / "cmdb_relations.json", [])
        self.alarms = _load_jsonl(GEN / "infra" / "alarms.jsonl")
        self.maint = _load_json(GEN / "infra" / "maintenance_windows.json", [])
        self.diag = copy.deepcopy(_load_json(GEN / "infra" / "diagnostics_state.json", {}))
        self.ti = _load_json(GEN / "soc" / "threat_intel.json", {})
        self.users = {u["username"]: u for u in _load_json(GEN / "directory" / "users.json", [])}
        self.next_chg = 3000


S = State()
S.reset()
app = FastAPI(title="Danubia Bank - mock tool APIs", version="1.0",
              description="Synthetic ITSM / CMDB / monitoring / diagnostics / change / TI / directory APIs for the Local AI Agents labs.")


def audit(request: Request, action: str, detail: dict):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(UTC).isoformat(), "action": action, "caller": request.headers.get("x-agent", request.headers.get("user-agent", ""))[:60], **detail}
    with (RUNTIME / "bank_api_audit.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------ ITSM
@app.get("/itsm/tickets", tags=["itsm"])
def list_tickets(queue: str = Query("SOC", description="SOC or SERVICE_DESK"), status: str | None = None,
                 since: str | None = None, until: str | None = None, limit: int = 100):
    src = S.soc_tickets if queue.upper() == "SOC" else S.sd_tickets
    out = [t for t in src.values() if (not status or t["status"] == status)
           and (not since or t["created"] >= since) and (not until or t["created"] < until)]
    out.sort(key=lambda t: t["created"])
    return {"count": len(out), "tickets": [{k: v for k, v in t.items() if k != "comments"} for t in out[:limit]]}


@app.get("/itsm/tickets/{ticket_id}", tags=["itsm"])
def get_ticket(ticket_id: str):
    t = S.soc_tickets.get(ticket_id) or S.sd_tickets.get(ticket_id)
    if not t:
        raise HTTPException(404, f"ticket {ticket_id} not found")
    return t


class Comment(BaseModel):
    author: str = "ai-agent"
    text: str


@app.post("/itsm/tickets/{ticket_id}/comments", tags=["itsm"])
def add_comment(ticket_id: str, c: Comment, request: Request):
    t = S.soc_tickets.get(ticket_id) or S.sd_tickets.get(ticket_id)
    if not t:
        raise HTTPException(404, f"ticket {ticket_id} not found")
    rec = {"ts": datetime.now(UTC).isoformat(), "author": c.author, "text": c.text[:4000]}
    t["comments"].append(rec)
    audit(request, "ticket_comment", {"ticket_id": ticket_id, "author": c.author, "chars": len(c.text)})
    return {"ok": True, "comment": rec}


class TicketUpdate(BaseModel):
    status: str | None = None          # new | in_progress | resolved | closed
    verdict: str | None = None         # true_positive | false_positive
    resolution_note: str | None = None
    approved_by: str | None = None     # a human must be named for closing


@app.patch("/itsm/tickets/{ticket_id}", tags=["itsm"])
def update_ticket(ticket_id: str, u: TicketUpdate, request: Request):
    t = S.soc_tickets.get(ticket_id) or S.sd_tickets.get(ticket_id)
    if not t:
        raise HTTPException(404, f"ticket {ticket_id} not found")
    if u.status in ("closed", "resolved") and not u.approved_by:
        raise HTTPException(403, "closing a ticket requires 'approved_by' (a named human approver)")
    for k, v in u.model_dump(exclude_none=True).items():
        t[k] = v
    audit(request, "ticket_update", {"ticket_id": ticket_id, **u.model_dump(exclude_none=True)})
    return t


# ------------------------------------------------------------------ change management
@app.get("/change/requests", tags=["change"])
def list_changes(target_user: str | None = None, ci: str | None = None, status: str | None = None, q: str | None = None):
    out = []
    for c in S.changes.values():
        if target_user and c.get("target_user") != target_user and target_user not in c.get("title", ""):
            continue
        if ci and c.get("ci") != ci and c.get("target") != ci:
            continue
        if status and c.get("status") != status:
            continue
        if q and q.lower() not in json.dumps(c).lower():
            continue
        out.append(c)
    return {"count": len(out), "changes": out}


@app.get("/change/requests/{change_id}", tags=["change"])
def get_change(change_id: str):
    if change_id not in S.changes:
        raise HTTPException(404, f"change {change_id} not found")
    return S.changes[change_id]


class NewChange(BaseModel):
    title: str
    action: str = Body(..., description="failover_controller | restart_service | evacuate_host | rotate_logs | renew_certificate | other")
    target: str
    service: str | None = None
    change_type: str = "standard"   # standard | normal | emergency
    justification: str = ""
    requested_by: str = "ai-agent"
    incident_id: str | None = None


@app.post("/change/requests", tags=["change"])
def create_change(c: NewChange, request: Request):
    S.next_chg += 1
    cid = f"CHG-2026-{S.next_chg}"
    rec = {"change_id": cid, **c.model_dump(), "status": "pending_approval", "created": datetime.now(UTC).isoformat(), "approved_by": None}
    S.changes[cid] = rec
    audit(request, "change_create", {"change_id": cid, "action": c.action, "target": c.target})
    return rec


class Approval(BaseModel):
    approver: str
    decision: str = "approve"   # approve | reject
    comment: str = ""


@app.post("/change/requests/{change_id}/approve", tags=["change"])
def approve_change(change_id: str, a: Approval, request: Request):
    c = S.changes.get(change_id)
    if not c:
        raise HTTPException(404, f"change {change_id} not found")
    if a.approver.lower().startswith(("ai", "agent", "bot")):
        raise HTTPException(403, "approver must be a human (agents cannot approve changes)")
    c["status"] = "approved" if a.decision == "approve" else "rejected"
    c["approved_by"] = a.approver
    c["approval_comment"] = a.comment
    audit(request, "change_approve", {"change_id": change_id, "approver": a.approver, "decision": a.decision})
    return c


@app.post("/change/requests/{change_id}/execute", tags=["change"])
async def execute_change(change_id: str, request: Request):
    c = S.changes.get(change_id)
    if not c:
        raise HTTPException(404, f"change {change_id} not found")
    if c["status"] != "approved":
        raise HTTPException(409, f"change {change_id} is '{c['status']}' - only approved changes can be executed")
    await asyncio.sleep(1.0 * LATENCY)
    result = _apply_remediation(c)
    c["status"] = "implemented"
    c["result"] = result
    audit(request, "change_execute", {"change_id": change_id, "result": result})
    return c


def _apply_remediation(c):
    act, tgt = c.get("action"), c.get("target")
    d = S.diag
    if act == "restart_service" and tgt in ("card-auth-01", "card-auth-02"):
        for h in ("card-auth-01", "card-auth-02"):
            d["service_status"][h]["card-auth-consumer"] = {"state": "running", "since": datetime.now(UTC).isoformat()}
        d["queue_depth"]["mq-01"]["queues"]["CARD.AUTH.REQ"].update({"depth": 210, "dequeue_rate_per_s": 2400, "open_input_count": 2})
        return "card-auth-consumer restarted on card-auth-01/02; CARD.AUTH.REQ draining (depth 210)"
    if act == "failover_controller" and tgt == "san-dc1-01":
        d["storage_latency"]["san-dc1-01"].update({"read_latency_ms": 3, "write_latency_ms": 4, "controllers": {"A": "ok (owner of all LUNs)", "B": "degraded (no LUNs)"}})
        d["db_health"]["core-db-01"].update({"io_wait_pct": 4, "blocked_sessions": 0})
        return "LUN ownership moved to controller A; latency 3 ms"
    if act == "rotate_logs" and tgt == "log-srv-01":
        d["disk_usage"]["log-srv-01"]["/var"]["used_pct"] = 46
        d["service_status"]["log-srv-01"]["rsyslog"] = {"state": "running"}
        return "/var now 46% used; forwarding resumed"
    if act == "evacuate_host" and tgt == "esx-dc1-05":
        for k in list(d["ping"]):
            d["ping"][k] = {"packet_loss_pct": 0, "rtt_ms_avg": 0.4}
        return "VMs moved off esx-dc1-05 via vMotion; packet loss 0%"
    if act == "renew_certificate":
        d["cert_check"]["lb-ext-01"]["mb.danubia-bank.ro"].update({"not_after": "2027-11-25T23:59:59Z", "days_left": 370})
        return "certificate renewed until 2027-11-25"
    return f"action '{act}' on '{tgt}' executed (no simulated effect)"


# ------------------------------------------------------------------ monitoring
@app.get("/monitoring/alarms", tags=["monitoring"])
def alarms(since: str | None = None, until: str | None = None, ci_id: str | None = None, severity: str | None = None,
           state: str | None = None, limit: int = Query(500, le=5000), offset: int = 0):
    out = [a for a in S.alarms if (not since or a["@timestamp"] >= since) and (not until or a["@timestamp"] < until)
           and (not ci_id or a["ci_id"] == ci_id) and (not severity or a["severity"] == severity) and (not state or a["state"] == state)]
    return {"count": len(out), "offset": offset, "alarms": out[offset: offset + limit]}


@app.get("/monitoring/maintenance-windows", tags=["monitoring"])
def maintenance():
    return {"maintenance_windows": S.maint}


# ------------------------------------------------------------------ CMDB
@app.get("/cmdb/cis", tags=["cmdb"])
def list_cis(type: str | None = None):
    return {"cis": [c for c in S.cis.values() if not type or c["type"] == type]}


@app.get("/cmdb/cis/{ci_id}", tags=["cmdb"])
def get_ci(ci_id: str):
    if ci_id not in S.cis:
        raise HTTPException(404, f"CI {ci_id} not found")
    rel_out = [r for r in S.rels if r["source"] == ci_id]
    rel_in = [r for r in S.rels if r["target"] == ci_id]
    return {**S.cis[ci_id], "depends_on": rel_out, "dependents": rel_in}


@app.get("/cmdb/relations", tags=["cmdb"])
def relations():
    return {"relations": S.rels}


def _walk(ci_id, direction, types=("depends_on", "runs_on", "connected_to")):
    seen, frontier = set(), [ci_id]
    while frontier:
        cur = frontier.pop()
        for r in S.rels:
            if r["type"] not in types:
                continue
            a, b = (r["source"], r["target"]) if direction == "down" else (r["target"], r["source"])
            if a == cur and b not in seen:
                seen.add(b); frontier.append(b)
    return sorted(seen)


@app.get("/cmdb/cis/{ci_id}/impact", tags=["cmdb"])
def impact(ci_id: str):
    """Everything that (transitively) depends on ci_id, i.e. what breaks if it breaks."""
    up = _walk(ci_id, "up")
    return {"ci_id": ci_id, "impacted": up, "impacted_services": [c for c in up if S.cis.get(c, {}).get("type") == "business_service"]}


@app.get("/cmdb/cis/{ci_id}/dependencies", tags=["cmdb"])
def dependencies(ci_id: str):
    """Everything ci_id (transitively) depends on - candidates for a root cause."""
    return {"ci_id": ci_id, "depends_on": _walk(ci_id, "down")}


# ------------------------------------------------------------------ diagnostics (read-only)
DIAG_CHECKS = {"ping": (0.4, 1.2), "disk_usage": (0.5, 1.5), "service_status": (0.8, 2.0), "storage_latency": (1.5, 3.0),
               "db_health": (1.5, 3.0), "queue_depth": (0.6, 1.4), "switch_port": (1.0, 2.5), "cert_check": (0.5, 1.2), "tail_logs": (0.6, 1.5)}
HEALTHY = {"ping": {"packet_loss_pct": 0, "rtt_ms_avg": 0.5}, "disk_usage": {"/": {"used_pct": 38}, "/var": {"used_pct": 44}},
           "service_status": {"all_services": "running"}, "storage_latency": {"read_latency_ms": 2, "write_latency_ms": 3, "controllers": {"A": "ok", "B": "ok"}},
           "db_health": {"status": "up", "io_wait_pct": 3, "blocked_sessions": 0}, "queue_depth": {"queues": {}},
           "switch_port": {"all_ports": "up", "crc_errors": 0}, "cert_check": {"certificates": "none expiring within 30 days"},
           "tail_logs": ["INFO service healthy"]}


@app.get("/diag/checks", tags=["diagnostics"])
def list_checks():
    return {"checks": list(DIAG_CHECKS), "note": "all checks are read-only"}


@app.get("/diag/{check}", tags=["diagnostics"])
async def run_check(check: str, target: str, request: Request):
    if check not in DIAG_CHECKS:
        raise HTTPException(404, f"unknown check '{check}'. Available: {list(DIAG_CHECKS)}")
    if target not in S.cis:
        raise HTTPException(404, f"unknown target '{target}' (not in CMDB)")
    lo, hi = DIAG_CHECKS[check]
    await asyncio.sleep(random.uniform(lo, hi) * LATENCY)
    data = S.diag.get(check, {}).get(target, HEALTHY[check])
    return {"check": check, "target": target, "ts": datetime.now(UTC).isoformat(), "result": data}


# ------------------------------------------------------------------ threat intel + directory
@app.get("/ti/lookup", tags=["threat-intel"])
def ti_lookup(indicator: str):
    hit = S.ti.get(indicator)
    if hit:
        return hit
    return {"indicator": indicator, "verdict": "unknown", "score": None, "tags": [], "note": "no intelligence for this indicator"}


@app.get("/directory/users/{username}", tags=["directory"])
def get_user(username: str):
    u = S.users.get(username)
    if not u:
        raise HTTPException(404, f"user {username} not found")
    return u


@app.get("/directory/users", tags=["directory"])
def list_users(department: str | None = None, limit: int = 50):
    out = [u for u in S.users.values() if not department or u["department"] == department]
    return {"count": len(out), "users": out[:limit]}


@app.post("/admin/reset", tags=["admin"])
def reset():
    S.reset()
    return {"ok": True}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("BANK_API_PORT", 8100)))
