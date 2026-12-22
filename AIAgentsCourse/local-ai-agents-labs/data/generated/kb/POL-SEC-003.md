---
doc_id: "POL-SEC-003"
title: "Data Classification Standard"
type: "policy"
classification: "internal"
allowed_groups: ["all"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Data Classification Standard (DCS-03)

| Level | Examples | Handling |
|---|---|---|
| Public | marketing pages, published tariffs | no restrictions |
| Internal | procedures, org charts | employees only |
| Confidential | customer data, IBANs, transaction data, credit files | need-to-know, encrypted at rest and in transit |
| Restricted | card PANs, authentication secrets, HR investigations, M&A | named individuals only, logging of every access |

Customer personal data (name + IBAN, CNP, phone, address) is **Confidential** at minimum.
Card numbers (PAN) are **Restricted** and fall under PCI DSS.
