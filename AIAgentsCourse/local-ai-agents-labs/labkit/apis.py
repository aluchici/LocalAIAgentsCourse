"""Client for the mock bank tool APIs (ITSM, change, monitoring, CMDB, diagnostics, TI, directory)."""
from __future__ import annotations

import httpx

from .config import CFG


class APIError(RuntimeError):
    pass


class Bank:
    def __init__(self, url: str | None = None, agent: str = "labkit", timeout: float = 120):
        self.base = (url or CFG.bank_url).rstrip("/")
        self.http = httpx.Client(timeout=timeout, headers={"x-agent": agent})
        self.ahttp = None

    def _get(self, path, **params):
        r = self.http.get(self.base + path, params={k: v for k, v in params.items() if v is not None})
        if r.status_code >= 400:
            raise APIError(f"[{r.status_code}] {r.json().get('detail', r.text)}")
        return r.json()

    def _send(self, method, path, body=None):
        r = self.http.request(method, self.base + path, json=body)
        if r.status_code >= 400:
            raise APIError(f"[{r.status_code}] {r.json().get('detail', r.text)}")
        return r.json()

    # ITSM
    def tickets(self, queue="SOC", status=None, since=None, until=None, limit=200):
        return self._get("/itsm/tickets", queue=queue, status=status, since=since, until=until, limit=limit)["tickets"]

    def ticket(self, ticket_id):
        return self._get(f"/itsm/tickets/{ticket_id}")

    def comment(self, ticket_id, text, author="ai-agent"):
        return self._send("POST", f"/itsm/tickets/{ticket_id}/comments", {"text": text, "author": author})

    def update_ticket(self, ticket_id, **fields):
        return self._send("PATCH", f"/itsm/tickets/{ticket_id}", fields)

    # change management
    def changes(self, target_user=None, ci=None, status=None, q=None):
        return self._get("/change/requests", target_user=target_user, ci=ci, status=status, q=q)["changes"]

    def create_change(self, **fields):
        return self._send("POST", "/change/requests", fields)

    def approve_change(self, change_id, approver, decision="approve", comment=""):
        return self._send("POST", f"/change/requests/{change_id}/approve", {"approver": approver, "decision": decision, "comment": comment})

    def execute_change(self, change_id):
        return self._send("POST", f"/change/requests/{change_id}/execute")

    # monitoring / CMDB
    def alarms(self, since=None, until=None, ci_id=None, severity=None, limit=5000):
        out, offset = [], 0
        while True:
            page = self._get("/monitoring/alarms", since=since, until=until, ci_id=ci_id, severity=severity, limit=min(limit, 5000), offset=offset)
            out += page["alarms"]
            offset += len(page["alarms"])
            if not page["alarms"] or offset >= page["count"] or len(out) >= limit:
                return out[:limit]

    def maintenance_windows(self):
        return self._get("/monitoring/maintenance-windows")["maintenance_windows"]

    def cis(self, type=None):
        return self._get("/cmdb/cis", type=type)["cis"]

    def ci(self, ci_id):
        return self._get(f"/cmdb/cis/{ci_id}")

    def relations(self):
        return self._get("/cmdb/relations")["relations"]

    def impact(self, ci_id):
        return self._get(f"/cmdb/cis/{ci_id}/impact")

    def dependencies(self, ci_id):
        return self._get(f"/cmdb/cis/{ci_id}/dependencies")

    # diagnostics (read-only, slow on purpose)
    def diag_checks(self):
        return self._get("/diag/checks")["checks"]

    def diag(self, check, target):
        return self._get(f"/diag/{check}", target=target)

    async def adiag(self, check, target):
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.get(self.base + f"/diag/{check}", params={"target": target})
            if r.status_code >= 400:
                return {"check": check, "target": target, "error": r.json().get("detail")}
            return r.json()

    # TI / directory
    def ti(self, indicator):
        return self._get("/ti/lookup", indicator=indicator)

    def user(self, username):
        return self._get(f"/directory/users/{username}")

    def reset(self):
        return self._send("POST", "/admin/reset")
