---
name: soc-auth-anomalies
description: Investigate AUTH-007 (failed logons then success) and AUTH-012 (impossible travel) alerts in logs-auth.
---
# Skill: authentication anomalies

## When to use
Tickets from rules AUTH-007 or AUTH-012. Playbooks PB-SOC-001 / PB-SOC-002.

## Procedure
1. Timeline of the user (one query, keep it small):
   `FROM logs-auth | WHERE user.name == "<user>" | KEEP @timestamp, event.action, event.code, source.ip, source.geo.country_iso_code, logon.type, user_agent.original | SORT @timestamp | LIMIT 60`
2. Classify the source IP:
   - inside 198.51.100.0/25 -> corporate VPN egress (Frankfurt). Check with `CIDR_MATCH(source.ip, "198.51.100.0/25")`.
   - 10.x and equal to the user's registered workstation IP (directory_lookup) -> internal, the user's own device.
   - anything else -> external: call ti_lookup.
3. Look for post-logon activity in logs-email for the same user:
   `FROM logs-email | WHERE email.to.address LIKE "<user>@*" AND event.action IN ("inbox-rule-created", "mailbox-export-requested") | LIMIT 10`
4. Decide using the playbook criteria. Password change (event.code 4723) right before a few failures = typo pattern.

## Output hints
- Account takeover -> verdict true_positive, next_action reset_credentials.
- VPN egress -> false_positive, close_with_tuning. Typo after password change -> false_positive, close_benign.
