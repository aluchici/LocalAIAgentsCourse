# RB-005 High CPU on a network device

**Owner:** NetOps

## Symptoms
- CPU above 85% for more than 15 minutes; slow CLI, SNMP timeouts, routing protocol flaps.

## Diagnosis
1. `show processes cpu sorted` to find the top process.
2. Control-plane traffic: check for broadcast storms, ARP floods or routing churn.
3. SNMP polling: too many pollers or a too-short interval can drive CPU up.

## Actions
- Apply or tighten control-plane policing (CoPP) through a change.
- Reduce polling frequency for non-critical metrics.
- If a known software bug is involved, schedule an upgrade in the next maintenance window.
