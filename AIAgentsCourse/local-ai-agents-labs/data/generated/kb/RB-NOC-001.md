---
doc_id: "RB-NOC-001"
title: "Runbook: Storage array latency (SAN)"
type: "runbook"
classification: "internal"
allowed_groups: ["noc", "it"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# RB-NOC-001 — SAN latency / degraded controller

**CIs:** san-dc1-01 (primary array, DC1). Dependent: all databases on DC1 (core-db-01, core-db-02, pay-db-01).

1. Check array health with the diagnostics tool `storage_latency` on san-dc1-01: read/write latency and controller status.
2. Normal read latency is < 5 ms. Above 20 ms, databases on the array show I/O wait and applications time out.
3. If a controller shows `degraded`, open a P1 with the storage vendor (contract SUP-8812) and **fail over** LUN ownership
   to the healthy controller (change type: emergency, requires approval by the on-call NOC lead).
4. Do not restart databases while storage latency is high — it prolongs recovery.
