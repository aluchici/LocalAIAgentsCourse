"""Health report that combines inventory, config audit, log analysis and checks (module 1.7)."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from .checks import check_many, load_lab_targets
from .inventory import filter_devices, load_inventory
from .parsers import audit_config_dir, brute_force_suspects, parse_auth_log


def build_health_report(run_checks: bool = True, unpatched_days: int = 90) -> dict:
    devices = load_inventory()
    findings = audit_config_dir()
    events, stats = parse_auth_log()
    suspects = brute_force_suspects(events)
    stale = filter_devices(devices, unpatched_days=unpatched_days)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inventory": {"devices": len(devices), "by_role": dict(Counter(d.role for d in devices))},
        "config_audit": {"findings": len(findings),
                         "by_rule": dict(Counter(f.rule_id for f in findings)),
                         "hosts_with_high": sorted({f.hostname for f in findings if f.severity == "high"})},
        "auth_log": {"lines": stats, "brute_force_suspects": suspects[:10],
                     "compromise_suspected": [s for s in suspects if s["later_success"]]},
        "patching": {"threshold_days": unpatched_days, "stale_hosts": len(stale),
                     "stale_critical": sorted(d.hostname for d in stale if d.criticality == "critical")},
    }
    if run_checks:
        results = check_many(load_lab_targets())
        report["reachability"] = {"checked": len(results), "down": [r.hostname for r in results if not r.ok]}
    return report


def render_markdown(r: dict) -> str:
    lines = [f"# Ops health report — {r['generated_at']}", "",
             f"**Inventory:** {r['inventory']['devices']} devices "
             f"({', '.join(f'{k}: {v}' for k, v in sorted(r['inventory']['by_role'].items()))})", "",
             "## Configuration audit",
             f"{r['config_audit']['findings']} findings. By rule: "
             + ", ".join(f"{k} {v}" for k, v in sorted(r['config_audit']['by_rule'].items())),
             f"Hosts with high-severity findings: {len(r['config_audit']['hosts_with_high'])}", "",
             "## Authentication",
             f"Brute-force suspects: {len(r['auth_log']['brute_force_suspects'])}; "
             f"**possible compromises: {len(r['auth_log']['compromise_suspected'])}**"]
    for s in r["auth_log"]["compromise_suspected"]:
        lines.append(f"- {s['hostname']} from {s['src_ip']} ({s['failures']} failures, then success) → RB-001 / RB-009")
    lines += ["", "## Patching",
              f"{r['patching']['stale_hosts']} hosts not patched for {r['patching']['threshold_days']}+ days; "
              f"critical: {', '.join(r['patching']['stale_critical']) or 'none'}"]
    if "reachability" in r:
        lines += ["", "## Reachability",
                  f"{r['reachability']['checked']} checked, down: {', '.join(r['reachability']['down']) or 'none'}"]
    return "\n".join(lines) + "\n"
