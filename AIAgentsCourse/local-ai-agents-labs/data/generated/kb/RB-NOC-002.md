---
doc_id: "RB-NOC-002"
title: "Runbook: Message queue backlog (card authorisation)"
type: "runbook"
classification: "internal"
allowed_groups: ["noc", "it"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# RB-NOC-002 — MQ queue depth high

**CIs:** mq-01 (IBM MQ), queue `CARD.AUTH.REQ`; consumer service `card-auth-consumer` on card-auth-01/02.

1. Check queue depth with diagnostic `queue_depth` (normal < 500 messages).
2. Check consumer with `service_status` (`card-auth-consumer`). A consumer in state `hung` stops draining the queue.
3. Remediation: restart `card-auth-consumer` (standard change, approval by on-call engineer). Expect the queue to drain within 5 minutes.
4. Card authorisation latency above 2 seconds causes declines at POS terminals — this is a customer-facing **P1**.
