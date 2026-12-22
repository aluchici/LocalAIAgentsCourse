---
doc_id: "PB-SOC-003"
title: "Playbook: Phishing with malicious attachment (MAIL-003)"
type: "playbook"
classification: "internal"
allowed_groups: ["soc", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Playbook PB-SOC-003 — Macro-enabled attachments and phishing

**Applies to:** MAIL-003. **MITRE:** T1566.001.

## Allow-listed partner domains
The following partner domains send macro-enabled reporting templates every month and are allow-listed: asig-partener.ro, leasing-danubia.ro, cardproc-services.eu, audit-firm-ro.ro.
A message from these domains **with SPF and DMARC pass** and a known-good attachment hash is benign.

## Investigation steps
1. Retrieve the message from `logs-email` (sender, SPF/DMARC result in `email_auth`, attachment name and SHA-256).
2. Look up sender domain and attachment hash in threat intel.
3. On the recipient's workstation (`logs-endpoint`) check whether Office (winword.exe / excel.exe) spawned a child process
   — especially `powershell.exe`, `cmd.exe`, `mshta.exe`, `rundll32.exe`.
4. In `logs-proxy` check for new connections from the workstation after the email was opened (beaconing = periodic small requests).

## Verdicts and actions
- Child process + beaconing = **true positive**: isolate the workstation (`contain_host`), block sender domain and C2 domain,
  purge the message from all mailboxes, escalate to IR.
- Partner domain, auth pass, no child process = benign (`close_benign`).
- Lookalike domains (e.g. extra words such as "-secure", "-alerts", wrong TLD) are a strong phishing indicator.
