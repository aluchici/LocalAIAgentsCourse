---
doc_id: "POL-AI-001"
title: "Acceptable Use of AI Tools"
type: "policy"
classification: "internal"
allowed_groups: ["all"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Acceptable Use of AI Tools (AIU-01), effective 1 July 2026

## Approved tools
- The internal AI gateway (`ai-gateway.danubia-bank.ro`) and the applications connected to it: chat portal, document summariser,
  code assistant, SOC reviewer, HR policy bot.
- Microsoft 365 Copilot within the bank tenant.

## Prohibited
1. Using **public AI services** (e.g. consumer chatbots, free online translators or AI file converters) for any bank work.
   Using them from bank devices is "shadow AI" and is monitored via proxy logs.
2. Entering **Confidential or Restricted data** (customer names with IBAN/CNP/card numbers, credentials, API keys)
   into any AI tool not approved for that classification. The internal gateway is approved up to Confidential;
   Restricted data (card PANs, passwords, keys) must never be entered.
3. Generating content that is discriminatory, harassing, or that could be used to deceive customers (e.g. phishing texts).
4. Using AI output for credit decisions without human review (EU AI Act high-risk use).
5. Personal, non-work use beyond occasional incidental use.

## Monitoring and privacy
Usage is monitored for security and capacity. Monitoring is **pseudonymised**; re-identification requires approval from
HR and the DPO and is allowed only for confirmed policy violations. Aggregated reports never show groups smaller than **5 people**.
Prompt contents are retained for **30 days** and only in redacted form.
