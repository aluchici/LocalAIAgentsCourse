"""Load, clean and query the device inventory (modules 1.2, 1.4)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from .models import CRIT_RANK, Device

try:
    from labkit import DATA_DIR
except ImportError:  # toolkit used outside the course repo
    DATA_DIR = Path("data")

DEFAULT_INVENTORY = DATA_DIR / "inventory" / "inventory.csv"


def _rows(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    if path.suffix in (".yaml", ".yml"):
        doc = yaml.safe_load(path.read_text())
        rows = []
        for site, s in doc["sites"].items():
            for d in s["devices"]:
                rows.append({**d, "site": site, "mgmt_subnet": s.get("mgmt_subnet", "")})
        return rows
    with open(path, newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#") and not ln.startswith("TOTAL,")]
    return list(csv.DictReader(lines))


def load_inventory(path: str | Path = DEFAULT_INVENTORY, *, strict: bool = False) -> list[Device]:
    """Load CSV / JSON / YAML inventory into validated, de-duplicated Device objects.

    Invalid rows are skipped (or raise if strict=True). Use load_inventory_report()
    to see what was rejected and why.
    """
    devices, _ = load_inventory_report(path, strict=strict)
    return devices


def load_inventory_report(path: str | Path = DEFAULT_INVENTORY, *, strict: bool = False):
    devices: dict[str, Device] = {}
    rejected: list[dict] = []
    for i, row in enumerate(_rows(Path(path)), start=1):
        row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
        try:
            d = Device(**row)
        except ValidationError as e:
            if strict:
                raise
            rejected.append({"row": i, "hostname": row.get("hostname"),
                             "errors": "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())})
            continue
        devices.setdefault(d.hostname, d)   # first occurrence wins
    return list(devices.values()), rejected


def filter_devices(devices: list[Device], *, site: str | None = None, role: str | None = None,
                   min_criticality: str | None = None, pci_scope: bool | None = None,
                   unpatched_days: int | None = None) -> list[Device]:
    """Filter by any combination of criteria."""
    out = []
    for d in devices:
        if site and d.site != site:
            continue
        if role and d.role != role:
            continue
        if min_criticality and CRIT_RANK[d.criticality] < CRIT_RANK[min_criticality]:
            continue
        if pci_scope is not None and d.pci_scope != pci_scope:
            continue
        if unpatched_days is not None:
            age = d.days_since_patch()
            if age is None or age < unpatched_days:
                continue
        out.append(d)
    return out


def by_hostname(devices: list[Device]) -> dict[str, Device]:
    return {d.hostname: d for d in devices}
