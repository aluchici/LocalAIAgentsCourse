---
doc_id: "POL-AI-002"
title: "AI Model Risk Management standard"
type: "policy"
classification: "internal"
allowed_groups: ["ai-governance", "risk", "it", "soc-leads"]
owner: "CISO Office"
updated: "2026-09-15"
tags: []
---

# AI Model Risk Management standard (MRM-AI-02)

- Every model or adapter used in production gets an entry in the **model inventory** with: owner, version, base model and licence,
  training-data lineage (dataset hash), evaluation results, intended use, limitations and approval date.
- Fine-tuned adapters are versioned with semantic versions (`major.minor.patch`); any retraining is a new minor version.
- Validation by the independent Model Validation team is required before first production use and after any major change.
- Rollback to the previous approved version must be possible within **1 hour**.
- Annual review; continuous monitoring of accuracy drift with a threshold of **5 percentage points** triggering re-validation.
