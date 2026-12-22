# RB-001 Responding to SSH brute-force activity

**Owner:** SOC · **Applies to:** Linux servers, network devices · **Severity guide:** P2 (P1 if a login succeeded)

## Symptoms
- Many `Failed password` entries in `auth.log` from one or a few source addresses.
- `Invalid user` attempts for generic names such as admin, root, test or oracle.
- Alert "SSH brute force" from the SIEM.

## Triage
1. Count failed attempts per source IP over the last hour. More than 50 failures from one source is a brute-force pattern.
2. Check whether any `Accepted` login came from the same source. **A success after many failures means a possible compromise: escalate to P1 and call the SOC duty officer.**
3. Check whether the source is internal (10.0.0.0/8) or external. Internal sources may be a misconfigured script or a compromised host.

## Containment
- External source: request a temporary firewall block (see RB-008). Blocks require approval from the security on-call; default duration 24 hours.
- Internal source: open a security ticket for the owner of the source host. Do not block internal management subnets without CAB approval.
- Never disable logging or delete log files during an investigation.

## Hardening follow-up
- Confirm password authentication is disabled for SSH on servers (`PasswordAuthentication no`).
- Confirm VTY lines on network devices accept SSH only (see config baseline SSH-ONLY).
