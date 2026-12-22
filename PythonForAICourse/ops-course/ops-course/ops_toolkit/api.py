"""Secure client for the lab REST APIs (module 1.5).

Good habits baked in: token from the environment (never in code), TLS verified
against a CA bundle, timeouts on every call, retries with backoff only for safe
errors, pagination handled for you, and no secrets in logs.
"""
from __future__ import annotations

from typing import Any, Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .models import TicketRequest


class LabAPIError(RuntimeError):
    def __init__(self, status: int, detail: Any):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class LabClient:
    def __init__(self, base_url: str | None = None, token: str | None = None,
                 ca_bundle: str | bool | None = None, timeout: float = 10.0, actor: str = "ops-toolkit"):
        from labkit import get_settings

        s = get_settings()
        self.base_url = (base_url or s.lab_api_url).rstrip("/")
        self.timeout = timeout
        self.actor = actor
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token or s.lab_api_token}",
                                     "User-Agent": "ops-toolkit/1.0"})
        # Passed on every request: requests lets REQUESTS_CA_BUNDLE (common on corporate
        # laptops) silently override session.verify, so we never rely on the session setting.
        self.verify = (ca_bundle if ca_bundle is not None else s.lab_ca_bundle) if self.base_url.startswith("https") else True
        retry = Retry(total=3, backoff_factor=0.3, status_forcelist=(502, 503, 504),
                      allowed_methods=frozenset({"GET"}))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def __repr__(self) -> str:  # never print the token
        return f"LabClient(base_url={self.base_url!r}, actor={self.actor!r})"

    def _req(self, method: str, path: str, **kw) -> Any:
        r = self.session.request(method, f"{self.base_url}{path}", timeout=self.timeout, verify=self.verify, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise LabAPIError(r.status_code, detail)
        return r.json()

    # inventory
    def iter_devices(self, page_size: int = 50, **filters) -> Iterator[dict]:
        offset = 0
        while offset is not None:
            page = self._req("GET", "/api/v1/devices", params={**filters, "limit": page_size, "offset": offset})
            yield from page["items"]
            offset = page["next_offset"]

    def list_devices(self, **filters) -> list[dict]:
        return list(self.iter_devices(**filters))

    def get_device(self, hostname: str) -> dict:
        return self._req("GET", f"/api/v1/devices/{hostname}")

    def device_status(self, hostname: str) -> dict:
        return self._req("GET", f"/api/v1/devices/{hostname}/status")

    # tickets
    def list_tickets(self, **filters) -> list[dict]:
        return self._req("GET", "/api/v1/tickets", params=filters)["items"]

    def get_ticket(self, ticket_id: str) -> dict:
        return self._req("GET", f"/api/v1/tickets/{ticket_id}")

    def create_ticket(self, req: TicketRequest | dict) -> dict:
        req = req if isinstance(req, TicketRequest) else TicketRequest(**req)
        return self._req("POST", "/api/v1/tickets", json={**req.model_dump(), "opened_by": self.actor})

    def add_ticket_note(self, ticket_id: str, note: str) -> dict:
        return self._req("PATCH", f"/api/v1/tickets/{ticket_id}", json={"note": note, "by": self.actor})

    # firewall
    def request_block(self, ip: str, reason: str, ticket_id: str | None = None, duration_hours: int = 24) -> dict:
        return self._req("POST", "/api/v1/firewall/blocks",
                         json={"ip": ip, "reason": reason, "ticket_id": ticket_id,
                               "duration_hours": duration_hours, "requested_by": self.actor})

    def approve_block(self, block_id: str, approver: str) -> dict:
        return self._req("POST", f"/api/v1/firewall/blocks/{block_id}/approve", json={"approver": approver})

    def list_blocks(self, status: str | None = None) -> list[dict]:
        return self._req("GET", "/api/v1/firewall/blocks", params={"status": status} if status else None)["items"]

    def audit(self, limit: int = 50) -> list[dict]:
        return self._req("GET", "/api/v1/audit", params={"limit": limit})["items"]
