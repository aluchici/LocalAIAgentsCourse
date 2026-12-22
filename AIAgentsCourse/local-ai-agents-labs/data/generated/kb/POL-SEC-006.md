---
doc_id: "POL-SEC-006"
title: "Remote access and VPN standard"
type: "policy"
classification: "internal"
allowed_groups: ["all"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Remote access and VPN standard

- Remote access uses GlobalProtect VPN with MFA. Split tunnelling is disabled.
- Traffic from travelling employees exits through the **Frankfurt PoP**, egress range **198.51.100.0/25**; this is why
  logons can appear to originate in Germany.
- Access from outside the EU requires prior approval from the line manager and the CISO.
- Unmanaged devices are not allowed to connect to the VPN.
