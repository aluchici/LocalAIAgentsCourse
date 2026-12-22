---
doc_id: "PB-SOC-001"
title: "Playbook: Brute force and password spraying (AUTH-007)"
type: "playbook"
classification: "internal"
allowed_groups: ["soc", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Playbook PB-SOC-001 — Brute force and password spraying

**Applies to:** SIEM rule AUTH-007 "Multiple failed logons followed by success". **MITRE:** T1110.

## 1. Triage questions
1. Where do the failures come from? Query `logs-auth` for `event.action: logon-failed` on the user for ±2 hours.
2. Is the source internal (10.0.0.0/8) and equal to the user's registered workstation (see directory)?
3. Did a password change (event code 4723) happen in the previous 60 minutes?
4. After the successful logon, was there follow-on activity: new inbox rules, mailbox exports, MFA changes?

## 2. False-positive criteria (all must hold)
- Fewer than **10** failures, all from the user's own registered workstation,
- within **15 minutes** after a password change (4723),
- no follow-on mailbox or privilege activity.
Close as *benign* (`close_benign`) and add a note "typo after password change".

## 3. True-positive indicators
- External source IP, especially with non-browser user agents (`python-requests`, `curl`, `Go-http-client`).
- More than 20 failures in under 30 minutes, or failures across many accounts from one IP (spraying).
- Inbox forwarding rule to an external address created after the successful logon — **treat as account takeover**.

## 4. Response
- Account takeover: action `reset_credentials` — reset password, revoke sessions and refresh tokens, remove malicious inbox rules,
  block the source IP at the perimeter, notify the user's manager.
- Escalate to Incident Response (L2) within **30 minutes** for severity high, **15 minutes** for critical.
- Check threat intel for the source IP with the TI lookup tool and attach the result to the ticket.
