# RB-012 Patching critical and PCI-scope servers

**Owner:** Systems team

## Policy
- Critical security patches: within 14 days of release for internet-facing and PCI-scope servers, 30 days for others.
- Servers not patched for more than 90 days are reported weekly to the CISO office.

## Procedure
1. Patch UAT first and run the application smoke tests.
2. Patch production in the approved window (Saturday 22:00 to Sunday 04:00), one node of a cluster at a time.
3. Verify service health and record the patch date in the inventory.
