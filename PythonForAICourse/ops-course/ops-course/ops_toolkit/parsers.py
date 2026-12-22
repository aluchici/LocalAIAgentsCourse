"""Parse logs and audit configs with regular expressions (module 1.4).

Every parser is tolerant: bad lines are counted and skipped, never fatal.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .models import Finding

try:
    from labkit import DATA_DIR
except ImportError:
    DATA_DIR = Path("data")

AUTH_RE = re.compile(
    r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}:\d{2}) (?P<host>\S+) sshd\[\d+\]: "
    r"(?:(?P<accepted>Accepted) (?P<method>\w+) for (?P<user>\S+)"
    r"|Failed password for (?:(?P<invalid>invalid user) )?(?P<fuser>\S+)"
    r"|Invalid user (?P<iuser>\S+)) from (?P<ip>[\d.]+) port (?P<port>\d+)"
)
FW_KV_RE = re.compile(r"(\w+)=(\S+)")
FW_HEAD_RE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(?P<fw>\S+)\s+(?P<rest>.*)$")
FW_REQUIRED = ("action", "src", "dst", "dport")


def parse_auth_line(line: str, year: int = 2026) -> dict | None:
    """Parse one sshd line into a dict, or None if it is not a login event.

    syslog lines carry no year, so we supply it.
    """
    m = AUTH_RE.match(line)
    if not m:
        return None
    g = m.groupdict()
    ts = datetime.strptime(f"{year} {g['ts']}", "%Y %b %d %H:%M:%S").replace(tzinfo=timezone.utc)
    if g["accepted"]:
        outcome, user = "accepted", g["user"]
    elif g["iuser"]:
        outcome, user = "invalid_user", g["iuser"]
    else:
        outcome, user = "failed", g["fuser"]
    return {"timestamp": ts, "hostname": g["host"], "outcome": outcome, "user": user,
            "src_ip": g["ip"], "port": int(g["port"]), "method": g["method"],
            "invalid_user": bool(g["invalid"]) or outcome == "invalid_user"}


def parse_auth_log(path: str | Path = DATA_DIR / "logs" / "auth.log", year: int = 2026) -> tuple[list[dict], dict]:
    """Return (events, stats). stats counts parsed, skipped and blank lines."""
    events, stats = [], Counter()
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                stats["blank"] += 1
                continue
            ev = parse_auth_line(line, year)
            if ev:
                events.append(ev)
                stats["parsed"] += 1
            else:
                stats["skipped"] += 1
    return events, dict(stats)


def parse_firewall_line(line: str) -> dict | None:
    m = FW_HEAD_RE.match(line.strip())
    if not m:
        return None
    kv = dict(FW_KV_RE.findall(m["rest"]))
    if any(k not in kv for k in FW_REQUIRED) or not kv["dport"].isdigit():
        return None
    return {"timestamp": datetime.strptime(m["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc),
            "firewall": m["fw"], "action": kv["action"], "src": kv["src"], "dst": kv["dst"],
            "proto": kv.get("proto"), "dport": int(kv["dport"]), "rule": kv.get("rule"),
            "bytes": int(kv["bytes"]) if kv.get("bytes", "").isdigit() else 0}


def parse_firewall_log(path: str | Path = DATA_DIR / "logs" / "firewall.log") -> tuple[list[dict], dict]:
    events, stats = [], Counter()
    with open(path, errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            ev = parse_firewall_line(line)
            if ev:
                events.append(ev)
                stats["parsed"] += 1
            else:
                stats["skipped"] += 1
    return events, dict(stats)


def failed_logins_by_source(events: list[dict], min_count: int = 1) -> list[tuple[str, int]]:
    c = Counter(e["src_ip"] for e in events if e["outcome"] != "accepted")
    return [(ip, n) for ip, n in c.most_common() if n >= min_count]


def brute_force_suspects(events: list[dict], threshold: int = 50) -> list[dict]:
    """Sources with >= threshold failures; flags any later success from the same source (RB-001)."""
    fails = Counter((e["src_ip"], e["hostname"]) for e in events if e["outcome"] != "accepted")
    out = []
    for (ip, host), n in fails.items():
        if n < threshold:
            continue
        success = any(e["outcome"] == "accepted" and e["src_ip"] == ip and e["hostname"] == host for e in events)
        out.append({"src_ip": ip, "hostname": host, "failures": n, "later_success": success})
    return sorted(out, key=lambda d: (-d["later_success"], -d["failures"]))


# --------------------------------------------------------------------------- configs
def load_policy(path: str | Path = DATA_DIR / "configs" / "baseline_policy.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def audit_config(text: str, policy: dict, hostname: str | None = None) -> list[Finding]:
    """Check one configuration against the baseline policy."""
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")]
    if hostname is None:
        hostname = next((ln.split()[1] for ln in lines if ln.startswith("hostname ")), "unknown")
    findings = []
    for rule in policy.get("required", []):
        rx = re.compile(rule["pattern"])
        if not any(rx.search(ln) for ln in lines):
            findings.append(Finding(hostname=hostname, rule_id=rule["id"], severity="medium",
                                    description=f"Missing: {rule['description']}"))
    for rule in policy.get("forbidden", []):
        rx = re.compile(rule["pattern"])
        for ln in lines:
            if rx.search(ln.strip()):
                findings.append(Finding(hostname=hostname, rule_id=rule["id"], severity="high",
                                        description=f"Forbidden: {rule['description']}", line=ln.strip()))
    return findings


def audit_config_dir(path: str | Path = DATA_DIR / "configs", policy: dict | None = None) -> list[Finding]:
    policy = policy or load_policy()
    out = []
    for cfg in sorted(Path(path).glob("*.cfg")):
        out += audit_config(cfg.read_text(errors="replace"), policy)
    return out
