# %% [markdown]
# # 1.7 Capstone: the Ops Toolkit
#
# **Day 1 · 60 min** — demo 10 · guided 25 · independent 15 · wrap-up 5 (+5 buffer)
#
# **You will:** turn today's functions into a real Python **package** with a command-line
# interface and an audit log, compare it with the reference toolkit, and review (then fix) a
# script that breaks every rule we learned.
#
# **Running project:** this *is* the project. On Day 2 the AI agent uses the reference package
# `ops_toolkit` (same design, fully tested) as its toolbox, so everyone starts tomorrow from the
# same working code, whatever happened in this exercise.
#
# > You write files with `%%writefile` cells: the first line names the file, the rest of the
# > cell becomes its content. Fill in the `...  # TODO` parts **inside** the cell, then run it again
# > to rewrite the file. Everything goes into `workspace/` next to this notebook.

# %% [markdown]
# ## 1. Demo: from notebook to package (instructor, 10 min)
#
# A **module** is one `.py` file; a **package** is a folder of modules with an `__init__.py`.
# We split by responsibility, so each file is small and testable:
#
# ```
# workspace/
# ├── pyproject.toml          # name, version, dependencies, console script
# ├── tests/                  # pytest tests (⭐ stretch)
# └── my_ops_toolkit/
#     ├── __init__.py         # package marker + version
#     ├── inventory.py        # Device model, load + filter   (1.2, 1.4, 1.6)
#     ├── parsers.py          # auth.log + config audit        (1.4)
#     ├── checks.py           # TCP checks in parallel         (1.5)
#     ├── report.py           # combine everything             (new)
#     └── cli.py              # argparse subcommands + audit log (new)
# ```
#
# `python -m my_ops_toolkit.cli <subcommand>` runs the CLI. Python finds the package through
# `PYTHONPATH` (we point it at `workspace/`); after `pip install -e workspace` you could type
# `my-ops-toolkit <subcommand>` instead, thanks to `[project.scripts]`.

# %%
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from labkit import DATA_DIR, OUTPUT_DIR, check

WS = Path("workspace").resolve()
(WS / "my_ops_toolkit").mkdir(parents=True, exist_ok=True)
(WS / "tests").mkdir(exist_ok=True)

os.environ["PYTHONPATH"] = str(WS)          # for `!python -m ...` and subprocess calls
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))             # for importing the package in this notebook


def fresh_import(name):
    """Re-import our package from disk after a %%writefile (Python caches imports)."""
    for m in [m for m in sys.modules if m.split(".")[0] == "my_ops_toolkit"]:
        del sys.modules[m]
    importlib.invalidate_caches()
    return importlib.import_module(name)


def run_cli(*args):
    """Run our CLI in a fresh Python process, like a user in a terminal would."""
    return subprocess.run([sys.executable, "-m", "my_ops_toolkit.cli", *args],
                          capture_output=True, text=True, timeout=120, cwd=WS)


print("workspace:", WS)

# %%
%%writefile workspace/pyproject.toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "my-ops-toolkit"
version = "0.1.0"
description = "Day 1 capstone: inventory, log/config audit, reachability checks"
requires-python = ">=3.12"
dependencies = ["pydantic>=2", "pyyaml", "labkit"]

[project.scripts]
my-ops-toolkit = "my_ops_toolkit.cli:main"

# %%
%%writefile workspace/my_ops_toolkit/__init__.py
"""My Ops Toolkit: the Day 1 capstone package."""
__version__ = "0.1.0"

# %% [markdown]
# Two modules come **ready-made** from earlier exercises (solution versions, so everyone has the
# same base): `parsers.py` from 1.4 and the port check from 1.5. Read them briefly; run the cells.

# %%
%%writefile workspace/my_ops_toolkit/parsers.py
"""Parse auth.log and audit configs against the hardening baseline (from module 1.4)."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import yaml

from labkit import DATA_DIR

AUTH_RE = re.compile(
    r"^(?P<ts>\w{3}\s+\d{1,2} [\d:]{8}) (?P<host>\S+) sshd\[\d+\]: "
    r"(?:(?P<accepted>Accepted) \w+ for (?P<user>\S+)"
    r"|Failed password for (?:invalid user )?(?P<fuser>\S+)"
    r"|Invalid user (?P<iuser>\S+)) from (?P<ip>[\d.]+) port \d+")


def parse_auth_log(path=DATA_DIR / "logs" / "auth.log"):
    """Return a list of login events (dicts); lines that do not match are skipped."""
    events = []
    with open(path, errors="replace") as f:
        for line in f:
            m = AUTH_RE.match(line)
            if m:
                events.append({"ts": m["ts"], "hostname": m["host"], "src_ip": m["ip"],
                               "outcome": "accepted" if m["accepted"] else "failed"})
    return events


def brute_force_suspects(events, threshold=50):
    """(src_ip, hostname) pairs with >= threshold failures, flagged if a success followed."""
    fails = Counter((e["src_ip"], e["hostname"]) for e in events if e["outcome"] == "failed")
    ok = {(e["src_ip"], e["hostname"]) for e in events if e["outcome"] == "accepted"}
    out = [{"src_ip": ip, "hostname": h, "failures": n, "later_success": (ip, h) in ok}
           for (ip, h), n in fails.items() if n >= threshold]
    return sorted(out, key=lambda s: (not s["later_success"], -s["failures"]))


def load_policy(path=DATA_DIR / "configs" / "baseline_policy.yaml"):
    return yaml.safe_load(Path(path).read_text())


def audit_config(text, policy, hostname):
    """Findings for one config: missing required lines (medium), forbidden lines (high)."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    findings = []
    for rule in policy["required"]:
        if not any(re.search(rule["pattern"], ln) for ln in lines):
            findings.append({"hostname": hostname, "rule_id": rule["id"], "severity": "medium",
                             "description": f"Missing: {rule['description']}"})
    for rule in policy["forbidden"]:
        for ln in lines:
            if re.search(rule["pattern"], ln.strip()):
                findings.append({"hostname": hostname, "rule_id": rule["id"], "severity": "high",
                                 "description": f"Forbidden: {rule['description']}", "line": ln.strip()})
    return findings


def audit_config_dir(path=DATA_DIR / "configs"):
    policy = load_policy()
    findings = []
    for cfg in sorted(Path(path).glob("*.cfg")):
        findings += audit_config(cfg.read_text(errors="replace"), policy, cfg.stem)
    return findings

# %% [markdown]
# ## 2. Guided exercises (25 min)
#
# ### Exercise 1 — `inventory.py`
#
# The `Device` model is your 1.6 `DeviceRow`. Complete:
# - `load_inventory(path)`: skip blank lines and lines starting with `#` or `TOTAL,`; build a
#   `Device` per row; on `ValidationError` **log a warning** (`log.warning(...)`, with the row number
#   and hostname) and skip it; keep only the **first** device per hostname. Return the list.
# - `filter_devices(devices, site=None, role=None, min_criticality=None)`: keep devices that match
#   every filter that is not `None` (`CRIT_RANK` compares criticalities).
#
# Libraries log with `logging.getLogger(__name__)` and never `print()`: the *application* (our
# CLI) decides where log messages go.

# %%
%%writefile workspace/my_ops_toolkit/inventory.py
"""Load and query the device inventory (modules 1.2, 1.4, 1.6)."""
from __future__ import annotations

import csv
import ipaddress
import logging
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ValidationError, field_validator

from labkit import DATA_DIR

log = logging.getLogger(__name__)
INVENTORY = DATA_DIR / "inventory" / "inventory.csv"
CRIT_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


class Device(BaseModel):
    hostname: str
    mgmt_ip: str
    site: str
    role: str
    criticality: Literal["low", "medium", "high", "critical"] = "medium"
    pci_scope: bool = False
    last_patched: date | None = None

    @field_validator("hostname", "site", "role", mode="before")
    @classmethod
    def _clean(cls, v):
        return str(v).strip().lower()

    @field_validator("mgmt_ip", mode="before")
    @classmethod
    def _ip(cls, v):
        return str(ipaddress.ip_address(str(v).strip()))

    @field_validator("criticality", mode="before")
    @classmethod
    def _crit(cls, v):
        return str(v or "").strip().lower() or "medium"

    @field_validator("pci_scope", mode="before")
    @classmethod
    def _pci(cls, v):
        return str(v).strip().lower() in ("true", "yes", "y", "1")

    @field_validator("last_patched", mode="before")
    @classmethod
    def _date(cls, v):
        v = str(v or "").strip()
        if not v:
            return None
        for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(v, fmt).date()
            except ValueError:
                pass
        raise ValueError(f"unrecognised date {v!r}")


def load_inventory(path=INVENTORY):
    """Validated, de-duplicated devices from a CSV export. Bad rows are logged and skipped."""
    ### BEGIN SOLUTION
    with open(path, newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith(("#", "TOTAL,"))]
    devices = {}
    for i, row in enumerate(csv.DictReader(lines), start=1):
        try:
            d = Device(**row)
        except ValidationError as e:
            log.warning("row %d (%s) rejected: %s", i, (row.get("hostname") or "").strip(), e.errors()[0]["msg"])
            continue
        devices.setdefault(d.hostname, d)
    return list(devices.values())
    ### END SOLUTION


def filter_devices(devices, site=None, role=None, min_criticality=None):
    ### BEGIN SOLUTION
    return [d for d in devices
            if (site is None or d.site == site)
            and (role is None or d.role == role)
            and (min_criticality is None or CRIT_RANK[d.criticality] >= CRIT_RANK[min_criticality])]
    ### END SOLUTION

# %%
inv = fresh_import("my_ops_toolkit.inventory")
devices = inv.load_inventory()
messy = inv.load_inventory(DATA_DIR / "inventory" / "inventory_messy.csv")   # warnings appear below
print(len(devices), "devices;", len(messy), "from the messy export")

check(len(devices) == 240 and isinstance(devices[0], inv.Device), "clean inventory: 240 Device objects")
check(len(messy) == 58, "messy export: 62 rows - 2 bad IPs - 2 duplicates = 58", hint="use dict.setdefault")
check([d.hostname for d in inv.filter_devices(devices, site="dc1", role="core")] == ["dc1-core-01", "dc1-core-02"],
      "filter by site and role")
check(len(inv.filter_devices(devices, min_criticality="high"))
      == sum(d.criticality in ("high", "critical") for d in devices), "min_criticality includes higher levels")

# %% [markdown]
# ### Exercise 2 — `checks.py` and `report.py`
#
# `port_state` is your 1.5 solution. Complete `check_all(targets, workers=16)`: run `port_state` on
# every target **in parallel** and return `[{"hostname", "target": "host:port", "state"}]` in input order.
#
# Then `build_report(run_checks=False)` returns a dict with the keys `devices` (count), `by_role`
# (role → count), `config_findings` (count), `hosts_with_high` (sorted hostnames with a high finding),
# `brute_force_suspects` (the list) and, only if `run_checks`, `down` (hostnames not `"up"`).

# %%
%%writefile workspace/my_ops_toolkit/checks.py
"""TCP reachability checks (module 1.5)."""
from __future__ import annotations

import csv
import socket
from concurrent.futures import ThreadPoolExecutor

from labkit import DATA_DIR


def load_targets(path=DATA_DIR / "lab_targets.csv"):
    with open(path, newline="") as f:
        return [{**r, "port": int(r["port"])} for r in csv.DictReader(f)]


def port_state(host, port, timeout=1.0):
    """'up' (banner received), 'slow' (connected, no banner in time) or 'down'."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as s:
            s.settimeout(timeout)
            try:
                s.recv(64)
                return "up"
            except (socket.timeout, TimeoutError):
                return "slow"
    except OSError:
        return "down"


def check_all(targets, workers=16):
    ### BEGIN SOLUTION
    def one(t):
        return {"hostname": t["hostname"], "target": f"{t['host']}:{t['port']}",
                "state": port_state(t["host"], t["port"])}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, targets))
    ### END SOLUTION

# %%
%%writefile workspace/my_ops_toolkit/report.py
"""Combine inventory, config audit, auth log and checks into one health report."""
from __future__ import annotations

from collections import Counter

from .checks import check_all, load_targets
from .inventory import load_inventory
from .parsers import audit_config_dir, brute_force_suspects, parse_auth_log


def build_report(run_checks=False):
    ### BEGIN SOLUTION
    devices = load_inventory()
    findings = audit_config_dir()
    report = {
        "devices": len(devices),
        "by_role": dict(Counter(d.role for d in devices)),
        "config_findings": len(findings),
        "hosts_with_high": sorted({f["hostname"] for f in findings if f["severity"] == "high"}),
        "brute_force_suspects": brute_force_suspects(parse_auth_log()),
    }
    if run_checks:
        report["down"] = [r["hostname"] for r in check_all(load_targets()) if r["state"] != "up"]
    return report
    ### END SOLUTION


def render_markdown(r):
    lines = ["# Ops health report", "",
             f"**Inventory:** {r['devices']} devices ("
             + ", ".join(f"{k}: {v}" for k, v in sorted(r["by_role"].items())) + ")", "",
             f"**Config audit:** {r['config_findings']} findings; "
             f"{len(r['hosts_with_high'])} hosts with high severity", "",
             f"**Brute force:** {len(r['brute_force_suspects'])} suspects"]
    lines += [f"- {s['hostname']} from {s['src_ip']}: {s['failures']} failures, then SUCCESS"
              for s in r["brute_force_suspects"] if s["later_success"]]
    if "down" in r:
        lines += ["", f"**Reachability:** down/slow: {', '.join(r['down']) or 'none'}"]
    return "\n".join(lines) + "\n"

# %%
import ops_toolkit.report as ref_report
from ops_toolkit.parsers import brute_force_suspects, parse_auth_log

checks_mod = fresh_import("my_ops_toolkit.checks")
results = checks_mod.check_all(checks_mod.load_targets())
check(len(results) == 24 and results[0]["hostname"] == "dc1-core-01", "24 results, in input order")
check(sorted(r["hostname"] for r in results if r["state"] == "down") == ["dc1-acc-04", "dc1-acc-06"],
      "down targets found")

rep = fresh_import("my_ops_toolkit.report")
mine = rep.build_report(run_checks=True)
ref = ref_report.build_health_report(run_checks=False)      # the reference toolkit, for comparison
print(rep.render_markdown(mine))
check(mine["devices"] == ref["inventory"]["devices"] and mine["by_role"] == ref["inventory"]["by_role"],
      "inventory numbers match the reference")
check(mine["config_findings"] == ref["config_audit"]["findings"]
      and mine["hosts_with_high"] == ref["config_audit"]["hosts_with_high"], "config audit matches the reference")
ref_suspects = brute_force_suspects(parse_auth_log()[0])                # the report keeps only the top 10
check([(x["src_ip"], x["later_success"]) for x in mine["brute_force_suspects"]]
      == [(x["src_ip"], x["later_success"]) for x in ref_suspects], "brute-force suspects match the reference")
check(sorted(mine["down"]) == ["dc1-acc-04", "dc1-acc-06", "dc1-core-02"], "down/slow hosts listed")

# %% [markdown]
# ### Exercise 3 — `cli.py`: subcommands and an audit log
#
# `argparse` turns `python -m my_ops_toolkit.cli inventory --site dc1` into
# `cmd_inventory(site="dc1", ...)`. Each subcommand is registered with a small `@command`
# decorator (the registry pattern from 1.6's `@tool`), so adding one never touches the parser code.
#
# Every run writes **one JSON line** to `output/my_ops_audit.jsonl`: who, when, which command,
# which arguments, outcome, duration. Human-readable messages go to stderr through `logging`.
#
# Complete:
# - `cmd_audit_configs(high_only)`: print one line per finding (only `high` ones with `--high-only`);
#   return exit code `1` if any high finding exists, else `0` (so a cron job or CI can react);
# - `cmd_report(checks, out)`: build + render the report; write it to `out` if given, else print it;
# - in `main()`: call the command, set `status` (`"ok"`/`"error"`), `rc` and `duration_ms` on
#   `event`, write it with `audit_log().info(json.dumps(event))` **even if the command fails**
#   (`try/except/finally`), and return the exit code (`2` on error).

# %%
%%writefile workspace/my_ops_toolkit/cli.py
"""Command line for My Ops Toolkit.

    python -m my_ops_toolkit.cli inventory --site dc1 --role core
    python -m my_ops_toolkit.cli audit-configs --high-only
    python -m my_ops_toolkit.cli auth-summary --threshold 100
    python -m my_ops_toolkit.cli check
    python -m my_ops_toolkit.cli report [--checks] [--out FILE]
"""
from __future__ import annotations

import argparse
import getpass
import importlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from labkit import OUTPUT_DIR

log = logging.getLogger("my_ops_toolkit")
AUDIT_FILE = OUTPUT_DIR / "my_ops_audit.jsonl"
COMMANDS = {}


def command(name, help, args=()):
    """Register a subcommand. args = [(("--flag",), {argparse options}), ...]"""
    def deco(fn):
        COMMANDS[name] = {"fn": fn, "help": help, "args": args}
        return fn
    return deco


def audit_log():
    """A logger that appends one JSON object per line to AUDIT_FILE."""
    logger = logging.getLogger("my_ops_toolkit.audit")
    if not logger.handlers:
        AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(AUDIT_FILE)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False          # audit lines go to the file only
    return logger


@command("inventory", "list devices", [(("--site",), {}), (("--role",), {}),
                                       (("--min-criticality",), {"choices": ["low", "medium", "high", "critical"]})])
def cmd_inventory(site=None, role=None, min_criticality=None):
    from .inventory import filter_devices, load_inventory

    devices = filter_devices(load_inventory(), site=site, role=role, min_criticality=min_criticality)
    for d in devices:
        print(f"{d.hostname:<22} {d.mgmt_ip:<15} {d.role:<12} {d.criticality}")
    log.info("%d devices", len(devices))
    return 0


@command("audit-configs", "check configs against the hardening baseline",
         [(("--high-only",), {"action": "store_true"})])
def cmd_audit_configs(high_only=False):
    from .parsers import audit_config_dir

    ### BEGIN SOLUTION
    findings = audit_config_dir()
    if high_only:
        findings = [f for f in findings if f["severity"] == "high"]
    for f in findings:
        print(f"{f['hostname']:<16} {f['severity']:<7} {f['rule_id']:<12} {f['description']}")
    log.info("%d findings", len(findings))
    return 1 if any(f["severity"] == "high" for f in findings) else 0
    ### END SOLUTION


@command("auth-summary", "brute-force suspects from auth.log", [(("--threshold",), {"type": int, "default": 50})])
def cmd_auth_summary(threshold=50):
    from .parsers import brute_force_suspects, parse_auth_log

    for s in brute_force_suspects(parse_auth_log(), threshold):
        flag = "  <-- SUCCESS AFTER FAILURES" if s["later_success"] else ""
        print(f"{s['src_ip']:<16} -> {s['hostname']:<20} {s['failures']:>4} failures{flag}")
    return 0


@command("check", "parallel TCP checks of the lab targets", [(("--workers",), {"type": int, "default": 16})])
def cmd_check(workers=16):
    from .checks import check_all, load_targets

    results = check_all(load_targets(), workers=workers)
    for r in results:
        print(f"{r['hostname']:<16} {r['target']:<16} {r['state']}")
    return 0 if all(r["state"] == "up" for r in results) else 1


@command("report", "combined health report (markdown)",
         [(("--checks",), {"action": "store_true"}), (("--out",), {})])
def cmd_report(checks=False, out=None):
    from .report import build_report, render_markdown

    ### BEGIN SOLUTION
    md = render_markdown(build_report(run_checks=checks))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(md)
        log.warning("report written to %s", out)
    else:
        print(md)
    return 0
    ### END SOLUTION


def build_parser():
    p = argparse.ArgumentParser(prog="my-ops-toolkit", description="My Ops Toolkit")
    p.add_argument("-v", "--verbose", action="store_true", help="show info messages")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, spec in COMMANDS.items():
        s = sub.add_parser(name, help=spec["help"])
        for flags, options in spec["args"]:
            s.add_argument(*flags, **options)
    return p


def main(argv=None):
    try:                                            # optional plug-in commands (⭐ stretch)
        importlib.import_module("my_ops_toolkit.extra_commands")
    except ModuleNotFoundError as e:
        if e.name != "my_ops_toolkit.extra_commands":
            raise
    args = vars(build_parser().parse_args(argv))
    logging.basicConfig(level=logging.INFO if args.pop("verbose") else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    name = args.pop("cmd")
    event = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "user": getpass.getuser(),
             "command": name, "args": args}
    start = time.perf_counter()
    ### BEGIN SOLUTION
    rc = 2
    try:
        rc = COMMANDS[name]["fn"](**args)
        event.update(status="ok", rc=rc)
    except Exception as e:
        log.error("%s failed: %s", name, e)
        event.update(status="error", rc=rc, error=f"{type(e).__name__}: {e}")
    finally:
        event["duration_ms"] = round((time.perf_counter() - start) * 1000, 1)
        audit_log().info(json.dumps(event, default=str))
    return rc
    ### END SOLUTION


if __name__ == "__main__":
    # Import ourselves by package name, so plug-ins register into the same COMMANDS dict.
    from my_ops_toolkit.cli import main as package_main

    sys.exit(package_main())

# %% [markdown]
# Try it like a user would. `!` runs a shell command; `{sys.executable}` is this notebook's Python.

# %%
!{sys.executable} -m my_ops_toolkit.cli --help
!{sys.executable} -m my_ops_toolkit.cli -v inventory --site dc1 --role core
!{sys.executable} -m my_ops_toolkit.cli audit-configs --high-only | head -5

# %%
import json

audit_file = OUTPUT_DIR / "my_ops_audit.jsonl"
before = len(audit_file.read_text().splitlines()) if audit_file.exists() else 0

r_inv = run_cli("inventory", "--site", "br03")
r_aud = run_cli("audit-configs", "--high-only")
r_rep = run_cli("report", "--out", str(OUTPUT_DIR / "my_health_report.md"))
r_bad = run_cli("inventory", "--min-criticality", "urgent")          # argparse rejects it (exit 2)
print(r_inv.stdout[:200], r_bad.stderr.strip().splitlines()[-1], sep="\n")

events = [json.loads(x) for x in audit_file.read_text().splitlines()[before:]]
print(json.dumps(events[-1]))

check(r_inv.returncode == 0 and len(r_inv.stdout.splitlines()) == 10, "inventory --site br03 lists 10 devices")
check(r_aud.returncode == 1 and r_aud.stdout.count(" high ") >= 1 and " medium " not in r_aud.stdout,
      "audit-configs --high-only shows only high findings and exits 1", hint="return 1 if any high finding")
check(r_rep.returncode == 0 and "# Ops health report" in (OUTPUT_DIR / "my_health_report.md").read_text(),
      "report --out writes the markdown file")
check(len(events) == 3 and [e["command"] for e in events] == ["inventory", "audit-configs", "report"],
      "one audit line per run (argparse errors exit before running anything)")
check(all({"ts", "user", "command", "args", "status", "rc", "duration_ms"} <= set(e) for e in events),
      "audit lines have who/when/what/outcome/duration", hint="update `event` and log it in `finally`")

# %% [markdown]
# ### Compare with the reference toolkit
#
# The reference package `ops_toolkit` was installed with the course (`pip install -e .`), including
# the console script `ops-toolkit`. Same structure, plus tests, docstrings and Pydantic models
# everywhere. **Day 2 imports `ops_toolkit`, not your package**, so everyone starts tomorrow from
# identical, tested code. Keep yours: it is the proof you can build one.

# %%
!ops-toolkit report --no-checks || {sys.executable} -m ops_toolkit.cli report --no-checks

# %% [markdown]
# ## 3. Independent exercise (15 min) — code review
#
# A colleague wants to put this script into production. It "works on their laptop".
# **Do not run it.** Read it and list every problem you can find in `issues` (one short string
# each; there are at least 7), then write a fixed version.

# %%
%%writefile workspace/bad_status_check.py
import logging
import subprocess

import requests

logging.basicConfig(level=logging.INFO)
TOKEN = "lab-token-change-me"
API = "https://localhost:8443"


def check_devices(hostnames, results=[]):
    for h in hostnames:
        try:
            out = subprocess.check_output(f"getent hosts {h}", shell=True, text=True)
            r = requests.get(f"{API}/api/v1/devices/{h}/status",
                             headers={"Authorization": "Bearer " + TOKEN}, verify=False)
            logging.info("checked %s with token %s", h, TOKEN)
            results.append({"host": h, "ip": out.split()[0], "status": r.json()})
        except:
            pass
    return results

# %%
issues = [
    ### BEGIN SOLUTION
    "hard-coded token in the source (ends up in git); read it from the environment",
    "verify=False disables TLS verification: anyone in the path can impersonate the API and steal the token",
    "shell=True with an f-string: a hostname like 'x; rm -rf /' runs a second command (injection)",
    "the token is written to the log",
    "no timeout on requests.get (and none on the subprocess): one hung device hangs the whole run",
    "bare except: pass hides every error, even typos and Ctrl+C; failures silently disappear",
    "mutable default argument results=[]: results pile up across calls",
    "no raise_for_status(): a 401/404 error body is stored as if it were a status",
    "no input validation of the hostname before using it in a command and a URL",
    ### END SOLUTION
]
print(len(issues), "issues found")
check(len(issues) >= 7, "at least 7 issues listed", hint="secrets, TLS, shell, logging, timeouts, errors, defaults")

# %% [markdown]
# Now write `workspace/fixed_status_check.py` with the **same purpose** and this contract:
#
# `check_devices(hostnames, results=None)` returns a list with one dict per hostname:
# `{"host": h, "ip": str | None, "status": dict | None, "error": str | None}`.
# - hostnames must match `^[a-z0-9-]+$`, otherwise `error="invalid hostname"` and **nothing is run**;
# - resolve with `subprocess.run(["getent", "hosts", h], ...)` (list args, timeout); not found → `ip=None`;
# - call the HTTPS API with the token from `get_settings()`, `verify=settings.lab_ca_bundle`, a timeout
#   and `raise_for_status()`; on `requests.RequestException` set `error` to a short message;
# - log each check **without** the token.

# %%
%%writefile workspace/fixed_status_check.py
import logging
import re
import subprocess

import requests

from labkit import get_settings

log = logging.getLogger(__name__)
HOSTNAME_RE = re.compile(r"^[a-z0-9-]+$")


def check_devices(hostnames, results=None):
    ### BEGIN SOLUTION
    settings = get_settings()
    results = [] if results is None else results
    headers = {"Authorization": f"Bearer {settings.lab_api_token}"}
    for h in hostnames:
        entry = {"host": h, "ip": None, "status": None, "error": None}
        results.append(entry)
        if not HOSTNAME_RE.match(h):
            entry["error"] = "invalid hostname"
            log.warning("skipped invalid hostname %r", h)
            continue
        try:
            dns = subprocess.run(["getent", "hosts", h], capture_output=True, text=True, timeout=5)
            if dns.returncode == 0 and dns.stdout.split():
                entry["ip"] = dns.stdout.split()[0]
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            log.warning("could not resolve %s: %s", h, type(e).__name__)
        try:
            r = requests.get(f"{settings.lab_api_https_url}/api/v1/devices/{h}/status",
                             headers=headers, verify=settings.lab_ca_bundle, timeout=5)
            r.raise_for_status()
            entry["status"] = r.json()
        except requests.RequestException as e:
            code = getattr(e.response, "status_code", None)
            entry["error"] = f"HTTP {code}" if code else type(e).__name__
        log.info("checked %s: %s", h, entry["error"] or "ok")
    return results
    ### END SOLUTION

# %% [markdown]
# The checks read your file's **code** (via `ast`, Python's own parser, so comments do not count) and
# then run it.

# %%
import ast
import contextlib
import io
import logging

from labkit import get_settings

src = (WS / "fixed_status_check.py").read_text()
tree = ast.parse(src)
calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def kw(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


def is_const(node, value):
    return isinstance(node, ast.Constant) and node.value is value


http_calls = [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr in ("get", "post", "request")
              and getattr(c.func.value, "id", "") in ("requests", "session", "s", "client")]
check(not any(is_const(kw(c, "shell"), True) for c in calls), "no shell=True")
check(not any(is_const(kw(c, "verify"), False) for c in calls), "TLS verification stays on")
check(http_calls and all(kw(c, "timeout") is not None for c in http_calls), "every HTTP call has a timeout")
check(not any(isinstance(n, ast.ExceptHandler) and n.type is None for n in ast.walk(tree)), "no bare except")
check(not any(isinstance(d, (ast.List, ast.Dict, ast.Set)) for f in ast.walk(tree)
              if isinstance(f, ast.FunctionDef) for d in f.args.defaults), "no mutable default arguments")
check(get_settings().lab_api_token not in src, "no hard-coded token")

sys.modules.pop("fixed_status_check", None)        # always load the latest version of the file
fixed = importlib.import_module("fixed_status_check")
logs, out, commands_run = io.StringIO(), io.StringIO(), []
real_run = subprocess.run


def spy_run(cmd, *a, **k):                           # record every command the fixed code runs
    commands_run.append(cmd)
    return real_run(cmd, *a, **k)


fixed.subprocess.run = spy_run
handler = logging.StreamHandler(logs)
logging.getLogger().addHandler(handler)
logging.getLogger().setLevel(logging.DEBUG)
try:
    with contextlib.redirect_stdout(out):
        res1 = fixed.check_devices(["dc1-core-01", "no-such-host", "x; echo INJECTED"])
        res2 = fixed.check_devices(["dc1-core-02"])
finally:
    fixed.subprocess.run = real_run
    logging.getLogger().removeHandler(handler)
    logging.getLogger().setLevel(logging.WARNING)
for row in res1 + res2:
    print(row)

check(len(res1) == 3 and len(res2) == 1, "results do not pile up between calls")
check(res1[0]["status"] and res1[0]["status"]["hostname"] == "dc1-core-01" and res1[0]["error"] is None,
      "status fetched over verified TLS")
check(res1[1]["status"] is None and "404" in str(res1[1]["error"]), "API errors are reported, not hidden")
check(res1[2]["error"] == "invalid hostname" and not any("INJECTED" in str(c) for c in commands_run),
      "malicious hostname rejected before anything runs")
check(get_settings().lab_api_token not in logs.getvalue() + out.getvalue(), "the token never appears in logs")

# %% [markdown]
# ## ⭐ Stretch — a `stale-patches` subcommand, with a test
#
# Add a plug-in module `extra_commands.py` (the CLI imports it automatically) with:
# - `stale_patches(devices, days=90, today=date(2026, 10, 19))`: devices whose `last_patched` is at
#   least `days` old, **oldest first** (lab "now" is 2026-10-19);
# - a `stale-patches` subcommand (`--days`, default 90; `--critical-only`) registered with `@command`.
#
# Then write a **pytest** test in `workspace/tests/test_stale.py` and run it.

# %%
%%writefile workspace/my_ops_toolkit/extra_commands.py
"""Plug-in subcommands, loaded by cli.main()."""
from __future__ import annotations

from datetime import date

from .cli import command
from .inventory import load_inventory

LAB_TODAY = date(2026, 10, 19)


def stale_patches(devices, days=90, today=LAB_TODAY):
    ### BEGIN SOLUTION
    stale = [d for d in devices if d.last_patched and (today - d.last_patched).days >= days]
    return sorted(stale, key=lambda d: d.last_patched)
    ### END SOLUTION


@command("stale-patches", "devices not patched for N days",
         [(("--days",), {"type": int, "default": 90}), (("--critical-only",), {"action": "store_true"})])
def cmd_stale_patches(days=90, critical_only=False):
    ### BEGIN SOLUTION
    devices = stale_patches(load_inventory(), days)
    if critical_only:
        devices = [d for d in devices if d.criticality == "critical"]
    for d in devices:
        print(f"{d.hostname:<22} {d.criticality:<9} {d.last_patched}  ({(LAB_TODAY - d.last_patched).days} days)")
    return 1 if devices else 0
    ### END SOLUTION

# %%
%%writefile workspace/tests/test_stale.py
from datetime import date

from my_ops_toolkit.extra_commands import stale_patches
from my_ops_toolkit.inventory import Device


def make(host, patched):
    return Device(hostname=host, mgmt_ip="10.0.0.1", site="lab", role="access", last_patched=patched)


def test_stale_patches_threshold_and_order():
    ### BEGIN SOLUTION
    devs = [make("a-01", "2026-10-01"), make("b-01", "2026-07-21"), make("c-01", "2026-01-05"),
            make("d-01", "")]
    result = stale_patches(devs, days=90, today=date(2026, 10, 19))
    assert [d.hostname for d in result] == ["c-01", "b-01"]   # exactly 90 days counts; oldest first
    ### END SOLUTION

# %%
r_test = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_stale.py"],
                        capture_output=True, text=True, timeout=120, cwd=WS)
print(r_test.stdout[-300:])
r_stale = run_cli("stale-patches", "--critical-only")
print(r_stale.stdout)

from ops_toolkit import filter_devices as ref_filter, load_inventory as ref_load

ref_stale = {d.hostname for d in ref_filter(ref_load(), unpatched_days=90) if d.criticality == "critical"}
check(r_test.returncode == 0 and "passed" in r_test.stdout, "pytest passes")
check({ln.split()[0] for ln in r_stale.stdout.splitlines()} == ref_stale, "stale-patches matches the reference")

# %% [markdown]
# ## Wrap-up
#
# - A package splits code by responsibility; `pyproject.toml` names it and its console script.
# - `argparse` subcommands + exit codes make your tools scriptable (cron, CI, and Day 2's agent).
# - Libraries log with `logging`; the application writes a JSON-lines **audit log** of every run.
# - Code review checklist: secrets from env, TLS verified, list args, timeouts, specific exceptions,
#   no mutable defaults, validate inputs, never log tokens.
#
# **Next (Day 2):** we start from the reference `ops_toolkit` and add data analysis, machine
# learning and, finally, an AI agent that uses these functions as its tools.
