# RB-008 Firewall rule changes and temporary blocks

**Owner:** Security engineering

## Principles
- Every firewall change is a change request with a business justification and an owner.
- Four-eyes principle: the requester cannot approve their own change.
- PCI-scope firewalls require approval by the security on-call **and** the PCI compliance owner.

## Temporary block of an external address
1. Confirm the address is external and not a known partner, payment processor or provider range.
2. Submit a block request through the firewall API or portal with: IP, reason, ticket number, duration (default 24h, maximum 7 days).
3. The request stays in `pending_approval` until the security on-call approves it.
4. After expiry, the block is removed automatically; extend only with a new approval.

## Never
- Never block internal management subnets or the monitoring servers.
- Never add an `any any allow` rule, even temporarily.
