---
doc_id: "GEN-AI-001"
title: "Using the internal AI gateway (FAQ)"
type: "guide"
classification: "internal"
allowed_groups: ["all"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# Internal AI gateway — FAQ

**Which models are available?** Open-weight models hosted on bank GPUs (DGX Spark cluster), e.g. Qwen3 and Llama families.
**Is my data sent outside the bank?** No. All inference runs on-premises; nothing leaves the bank network.
**Is usage logged?** Yes: user (pseudonymised), application, model, token counts and latency. Prompts are stored redacted for 30 days.
**Quotas:** 200 requests per user per hour on the chat portal; agents have per-application budgets.
**Support:** ai-platform@danubia-bank.ro.
