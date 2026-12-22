---
doc_id: "RB-NOC-004"
title: "Runbook: Disk full on log server"
type: "runbook"
classification: "internal"
allowed_groups: ["noc", "it", "soc"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# RB-NOC-004 — log-srv-01 disk usage

1. Check `disk_usage` on log-srv-01. Above 90% the syslog forwarder stops and every source host raises "log forwarding queue full".
2. Remediation: run the log rotation job and purge local spool older than 7 days (standard change).
3. Inform the SOC: log gaps must be recorded for audit (Logging standard).
