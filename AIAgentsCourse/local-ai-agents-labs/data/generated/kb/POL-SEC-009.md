---
doc_id: "POL-SEC-009"
title: "Logging and monitoring standard"
type: "policy"
classification: "internal"
allowed_groups: ["it", "soc", "soc-leads", "noc"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Logging and monitoring standard

- Security logs are retained **13 months** in Elasticsearch (hot 30 days, warm 90 days, then frozen).
- Index naming: `logs-<source>` (auth, endpoint, proxy, email). Alarms from infrastructure monitoring go to `alarms-infra`.
- Clocks are synchronised via NTP to ntp1/ntp2.danubia-bank.ro; maximum allowed drift is 1 second.
- Read-only access to security indices is granted to the `soc` role; AI agents receive dedicated read-only API keys.
