---
doc_id: "PB-SOC-004"
title: "Playbook: Suspicious PowerShell execution (EDR-021)"
type: "playbook"
classification: "internal"
allowed_groups: ["soc", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Playbook PB-SOC-004 — Encoded PowerShell

**Applies to:** EDR-021. **MITRE:** T1059.001.

## Decode first
The `-enc` argument is Base64 of a UTF-16LE string. Always decode it before deciding. Download cradles
(`DownloadString`, `IEX`, `Invoke-WebRequest` to unknown domains) are malicious until proven otherwise.

## Known benign pattern: SCCM maintenance window
SCCM (`ccmexec.exe`, account `svc_sccm`) runs encoded compliance scripts on servers during the
**monthly maintenance window: Tuesday 22:00–02:00 local time (20:00–24:00 UTC)**, standard change **CHG-2026-0990**.
Encoded PowerShell with parent `ccmexec.exe`, user `svc_sccm`, inside the window, that only collects
update/hotfix information, is benign → `close_with_tuning`.

## Malicious indicators
- Parent process is an Office application, `mshta.exe` or `wscript.exe`.
- Follow-on `rundll32.exe` loading a DLL from a user-writable path (`C:\Users\Public`, `%TEMP%`).
- Periodic outbound connections to a newly-seen domain.

## Response
`contain_host` (network isolation via EDR), collect memory image, escalate to IR within 30 minutes.
