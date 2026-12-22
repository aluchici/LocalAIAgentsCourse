---
doc_id: "RB-NOC-003"
title: "Runbook: Switch port flapping"
type: "runbook"
classification: "internal"
allowed_groups: ["noc", "it"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# RB-NOC-003 — Top-of-rack switch port flapping

1. Use diagnostic `switch_port` to read CRC errors and flap count on the port.
2. More than 10 flaps per hour or growing CRC errors → faulty optic or cable.
3. Remediation: move workloads off the affected ESXi host (vMotion), then replace the optic. Requires a normal change.
4. VM heartbeat alarms on that host are **symptoms**, not separate incidents.
