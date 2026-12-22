---
doc_id: "POL-SEC-002"
title: "Password and authentication standard"
type: "policy"
classification: "internal"
allowed_groups: ["all"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Password and authentication standard

- Minimum length: **14 characters** for standard accounts, **20 characters** for privileged (`adm_*`) accounts.
- Passwords expire only on suspicion of compromise (no periodic expiry) — NIST SP 800-63B alignment.
- Account lockout: **10 failed attempts within 15 minutes** locks the account for 30 minutes.
- MFA is mandatory for VPN, OWA, and all privileged access. Privileged access goes through the jump host SRV-DC1-JUMP01.
- Service accounts (`svc_*`) use managed passwords rotated every 90 days by the PAM vault.
