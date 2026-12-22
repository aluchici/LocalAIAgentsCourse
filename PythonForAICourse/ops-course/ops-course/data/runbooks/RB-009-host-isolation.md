# RB-009 Isolating a potentially compromised host

**Owner:** SOC · **Authority:** SOC duty officer or CISO delegate

## When
- EDR confirms malware, or a successful login follows a brute-force attack (see RB-001).

## Steps
1. Open or upgrade the incident to P1 with category security.
2. Notify the service owner and the business continuity contact for the application.
3. Isolate through EDR network containment; if unavailable, request a port shutdown from NetOps under emergency change.
4. Preserve evidence: do not reboot, do not wipe, take a memory capture if the SOC requests it.
5. Record every action with timestamp and operator in the incident ticket.

Isolation is a human decision. Automated tools may **recommend** isolation but must not perform it without approval.
