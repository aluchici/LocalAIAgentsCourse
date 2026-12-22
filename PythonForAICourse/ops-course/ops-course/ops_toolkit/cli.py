"""Command-line interface for the Ops Toolkit (module 1.7).

    ops-toolkit inventory --site dc1 --role core
    ops-toolkit audit-configs [--high-only]
    ops-toolkit auth-summary [--threshold 50]
    ops-toolkit check [--workers 16]
    ops-toolkit report [--no-checks] [--out output/health_report.md]

Also runnable as: python -m ops_toolkit.cli ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .audit import audited


@audited(actor="cli")
def cmd_inventory(site=None, role=None, min_criticality=None, as_json=False):
    from .inventory import filter_devices, load_inventory

    devs = filter_devices(load_inventory(), site=site, role=role, min_criticality=min_criticality)
    if as_json:
        print(json.dumps([d.model_dump(mode="json") for d in devs], indent=2))
    else:
        for d in devs:
            print(f"{d.hostname:<24} {d.mgmt_ip:<15} {d.role:<12} {d.criticality}")
        print(f"{len(devs)} devices", file=sys.stderr)
    return 0


@audited(actor="cli")
def cmd_audit_configs(high_only=False):
    from .parsers import audit_config_dir

    fs = audit_config_dir()
    if high_only:
        fs = [f for f in fs if f.severity == "high"]
    for f in fs:
        print(f"{f.hostname:<20} {f.severity:<7} {f.rule_id:<12} {f.description}")
    print(f"{len(fs)} findings", file=sys.stderr)
    return 1 if any(f.severity == "high" for f in fs) else 0


@audited(actor="cli")
def cmd_auth_summary(threshold=50):
    from .parsers import brute_force_suspects, parse_auth_log

    events, stats = parse_auth_log()
    print(f"lines: {stats}")
    for s in brute_force_suspects(events, threshold):
        flag = "  <-- SUCCESS AFTER FAILURES" if s["later_success"] else ""
        print(f"{s['src_ip']:<16} -> {s['hostname']:<22} {s['failures']:>5} failures{flag}")
    return 0


@audited(actor="cli")
def cmd_check(workers=16):
    from .checks import check_many, load_lab_targets

    for r in check_many(load_lab_targets(), max_workers=workers):
        print(f"{r.hostname:<20} {r.target:<18} {'UP  ' if r.ok else 'DOWN'} {r.latency_ms or '':>8} {r.detail}")
    return 0


@audited(actor="cli")
def cmd_report(no_checks=False, out=None):
    from .report import build_health_report, render_markdown

    md = render_markdown(build_health_report(run_checks=not no_checks))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(md)
        print(f"written {out}", file=sys.stderr)
    else:
        print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ops-toolkit", description="Ops Toolkit for the lab network")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inventory", help="list devices")
    s.add_argument("--site")
    s.add_argument("--role")
    s.add_argument("--min-criticality", choices=["low", "medium", "high", "critical"])
    s.add_argument("--json", action="store_true", dest="as_json")
    s = sub.add_parser("audit-configs", help="check configs against the hardening baseline")
    s.add_argument("--high-only", action="store_true")
    s = sub.add_parser("auth-summary", help="brute-force suspects from auth.log")
    s.add_argument("--threshold", type=int, default=50)
    s = sub.add_parser("check", help="parallel TCP checks of lab targets")
    s.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("report", help="combined health report (markdown)")
    s.add_argument("--no-checks", action="store_true")
    s.add_argument("--out")
    return p


def main(argv: list[str] | None = None) -> int:
    a = vars(build_parser().parse_args(argv))
    cmd = a.pop("cmd").replace("-", "_")
    return {"inventory": cmd_inventory, "audit_configs": cmd_audit_configs, "auth_summary": cmd_auth_summary,
            "check": cmd_check, "report": cmd_report}[cmd](**a)


if __name__ == "__main__":
    sys.exit(main())
