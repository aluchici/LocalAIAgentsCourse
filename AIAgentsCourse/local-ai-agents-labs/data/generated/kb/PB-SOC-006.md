---
doc_id: "PB-SOC-006"
title: "Playbook: Privileged group changes (IAM-004)"
type: "playbook"
classification: "internal"
allowed_groups: ["soc", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Playbook PB-SOC-006 — Additions to privileged groups

**Applies to:** IAM-004 (Domain Admins, Enterprise Admins, SQL-Prod-Admins). **MITRE:** T1098. Default severity **critical**.

## Rule of thumb
Every change to a privileged group **must be covered by an approved change request** that names the
target user, the group and a time window. Look the change up in the change-management API
(search by target user) and compare the time window with the event timestamp.

## Investigation steps
1. From `logs-auth` get the 4728 event: actor (`user.name`), `target_user.name`, `group.name`, and `winlog.event_data.Reason`.
2. Search change requests for the target user. Approved + matching window → benign (`close_benign`).
3. No matching change → check where the actor logged on from (source IP, host) in the previous hour.
4. Night-time changes (00:00–05:00 local) without a change are high-risk.

## Response
Unauthorised change: remove the membership, disable the actor's admin account pending investigation,
escalate to IR (`escalate_ir`) within **15 minutes** (critical SLA) and inform the SOC Lead by phone.
