---
doc_id: "PB-SOC-002"
title: "Playbook: Impossible travel (AUTH-012)"
type: "playbook"
classification: "internal"
allowed_groups: ["soc", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Playbook PB-SOC-002 — Impossible travel / anomalous geo-location

**Applies to:** AUTH-012. **MITRE:** T1078 Valid Accounts.

## Known benign sources
- Corporate VPN egress **198.51.100.0/25** is hosted at the **Frankfurt PoP** and geo-locates to **Germany (DE)**.
  Logons from this range are corporate VPN sessions, not travel. Threat intel tags these IPs `corporate-vpn-egress`.
- Approved travel is recorded in the HR travel calendar (directory field `travel_status`).

## Investigation steps
1. List all logons of the user in `logs-auth` for the day, ordered by time; note `source.ip`, `source.geo.*`, `logon.type`, `user_agent.original`.
2. Check whether the foreign IP is inside 198.51.100.0/25. If yes → false positive, action `close_with_tuning`
   (raise a tuning request to exclude the VPN egress range from AUTH-012).
3. If the IP is external and not corporate: check threat intel, and look in `logs-email` for `mailbox-export-requested`
   or `inbox-rule-created` events from that session.
4. Non-standard clients (python-requests, curl) on VPN/OWA are a strong compromise indicator.

## Response
Confirmed compromise: `reset_credentials`, revoke sessions, block IP, open an IR case if data access occurred (mailbox export = data access).
