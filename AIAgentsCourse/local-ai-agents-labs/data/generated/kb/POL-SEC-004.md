---
doc_id: "POL-SEC-004"
title: "Data Security Policy DSP-07: approved data transfer destinations"
type: "policy"
classification: "internal"
allowed_groups: ["soc", "soc-leads", "it", "noc"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# DSP-07 — Approved external data-transfer destinations

Only the following destinations may receive bulk data from the bank network:
1. `danubia-backup-prod.s3.eu-central-1.amazonaws.com` (nightly backups, service account `svc_backup`, encrypted with bank-managed keys).
2. `danubiabank.sharepoint.com` (Microsoft 365 tenant).
3. `sftp.cardproc-services.eu` (card processor settlement files, from SRV-DC1-APP02 only).

Any other destination requires a DLP exception approved by the CISO, recorded as a change request.
Transfers over **1 GB** to non-approved destinations generate alert NET-030.
