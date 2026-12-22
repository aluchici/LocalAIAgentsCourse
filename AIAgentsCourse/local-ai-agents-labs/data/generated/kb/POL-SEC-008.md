---
doc_id: "POL-SEC-008"
title: "Privileged Access Management standard"
type: "policy"
classification: "internal"
allowed_groups: ["it", "soc", "soc-leads", "noc"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Privileged Access Management standard

- Privileged accounts are separate identities named `adm_<surname><initial>` and are used only from the jump host.
- Membership in Domain Admins, Enterprise Admins and SQL-Prod-Admins requires an approved **normal change** (CAB) with a time window.
- Standing membership in Domain Admins is limited to **4** break-glass accounts kept in the PAM vault.
- Privileged sessions are recorded and retained for 1 year.
