---
doc_id: "PB-SOC-005"
title: "Playbook: Data exfiltration (NET-030)"
type: "playbook"
classification: "internal"
allowed_groups: ["soc", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Playbook PB-SOC-005 — Large outbound data transfers

**Applies to:** NET-030. **MITRE:** T1567.

## Approved destinations (Data Security Policy DSP-07)
- `danubia-backup-prod.s3.eu-central-1.amazonaws.com` — nightly backup by `svc_backup` from SRV-DC1-FS01 at ~23:00 UTC (30–45 GB).
- SharePoint Online / OneDrive for Business tenant `danubiabank.sharepoint.com`.
All other file-sharing services (e.g. file-drop.io, mega.nz, wetransfer.com) are **not sanctioned**.

## Investigation steps
1. In `logs-proxy`, aggregate `network.bytes_out` by destination and user for the 24 hours around the alert.
2. Is the destination on the approved list? Is the pattern recurring (same time every night)?
3. For user-initiated uploads, check `logs-auth` for preceding bulk file-share access (event 5140, `file.objects_read`).
4. Check whether a data-transfer exception was approved (change request or DLP exception).

## Verdicts
- Approved destination + service account + recurring schedule → benign, `close_with_tuning`.
- Unsanctioned destination, after hours, preceded by bulk reads of client data → **escalate_ir** immediately
  (potential GDPR breach: the DPO must be informed within 24 hours of confirmation).
