---
doc_id: "STD-ITIL-001"
title: "Incident priority matrix (ITIL)"
type: "standard"
classification: "internal"
allowed_groups: ["noc", "it", "soc", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Incident priority matrix (ITSM-STD-01)

Priority = f(Impact, Urgency).

| Impact \ Urgency | High | Medium | Low |
|---|---|---|---|
| **High** (customer-facing service down/degraded, many users, regulatory) | P1 | P2 | P3 |
| **Medium** (single service degraded, internal users, workaround exists) | P2 | P3 | P4 |
| **Low** (single user / non-production / no current effect) | P3 | P4 | P4 |

Urgency is **High** when the impact is happening now and grows over time; **Medium** when it will happen within days;
**Low** when there is no time pressure. Target resolution: P1 4 h, P2 8 h, P3 3 business days, P4 10 business days.
Customer-facing business services: Internet Banking, Mobile Banking, Card Authorization, Payments.
