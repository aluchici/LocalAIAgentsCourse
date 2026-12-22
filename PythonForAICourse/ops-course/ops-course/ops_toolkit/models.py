"""Validated data models (module 1.6). Pydantic turns messy input into trusted objects."""
from __future__ import annotations

import ipaddress
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Criticality = Literal["low", "medium", "high", "critical"]
CRIT_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


class Device(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    hostname: str
    mgmt_ip: str
    site: str
    role: str
    vendor: str = ""
    model: str = ""
    os_version: str = ""
    criticality: Criticality = "medium"
    environment: str = "prod"
    owner_team: str = ""
    mgmt_subnet: str = ""
    pci_scope: bool = False
    last_patched: date | None = None
    serial: str = ""

    @field_validator("hostname")
    @classmethod
    def _host(cls, v: str) -> str:
        return v.lower()

    @field_validator("mgmt_ip")
    @classmethod
    def _ip(cls, v: str) -> str:
        return str(ipaddress.ip_address(v))  # raises ValueError -> ValidationError

    @field_validator("criticality", mode="before")
    @classmethod
    def _crit(cls, v):
        return str(v).strip().lower() if v not in (None, "") else "medium"

    @field_validator("pci_scope", mode="before")
    @classmethod
    def _pci(cls, v):
        if isinstance(v, str):
            return v.strip().lower() in ("true", "yes", "y", "1")
        return bool(v)

    @field_validator("last_patched", mode="before")
    @classmethod
    def _date(cls, v):
        if v in (None, "") or (isinstance(v, float) and v != v):
            return None
        if isinstance(v, (date, datetime)):
            return v if isinstance(v, date) else v.date()
        for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(str(v).strip(), fmt).date()
            except ValueError:
                pass
        raise ValueError(f"unrecognised date {v!r}")

    def days_since_patch(self, today: date | None = None) -> int | None:
        if not self.last_patched:
            return None
        return ((today or date(2026, 10, 19)) - self.last_patched).days


class CheckResult(BaseModel):
    hostname: str
    target: str
    ok: bool
    latency_ms: float | None = None
    detail: str = ""


class Finding(BaseModel):
    hostname: str
    rule_id: str
    severity: Literal["low", "medium", "high"] = "medium"
    description: str
    line: str | None = None


class LoginEvent(BaseModel):
    timestamp: datetime
    hostname: str
    outcome: Literal["failed", "accepted", "invalid_user"]
    user: str
    src_ip: str
    port: int | None = None
    method: str | None = None


class TicketRequest(BaseModel):
    """What the agent may put in a ticket. Validated before any API call."""
    hostname: str = Field(pattern=r"^[a-z0-9-]+$")
    short_description: str = Field(min_length=5, max_length=160)
    description: str = Field(default="", max_length=4000)
    category: Literal["network", "hardware", "security", "capacity", "software", "access"] = "network"
    priority: Literal["P1", "P2", "P3", "P4"] = "P3"
