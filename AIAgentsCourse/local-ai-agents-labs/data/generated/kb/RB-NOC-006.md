---
doc_id: "RB-NOC-006"
title: "Runbook: Core banking application timeouts"
type: "runbook"
classification: "internal"
allowed_groups: ["noc", "it"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# RB-NOC-006 — core-app timeouts

Core banking (core-app-01/02) depends on core-db-01 (primary) on san-dc1-01. Timeouts in core-app almost always originate
downstream: check database health (`db_health`) and storage latency before touching the application servers.
Internet banking (ib-api), payments (pay-gw) and teller (teller-app) all call core-app, so their alarms are usually symptoms.
