---
doc_id: "RB-NOC-005"
title: "Runbook: TLS certificate expiry"
type: "runbook"
classification: "internal"
allowed_groups: ["noc", "it"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# RB-NOC-005 — Certificate expiry warnings

1. Use diagnostic `cert_check` on the load balancer virtual server.
2. Certificates expiring in less than 14 days need a renewal change; less than 3 days is P2.
3. Certificates are issued by the internal PKI team (pki@danubia-bank.ro) for internal names and by the public CA for internet-facing ones.
