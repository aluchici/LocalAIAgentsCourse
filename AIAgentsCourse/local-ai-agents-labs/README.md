# Building AI Agents on Local LLMs — Lab Kit

Hands-on labs for the 3-day course **"Building AI Agents on Local LLMs"** (NobleProg `localaiagents`).
Everything runs locally: open-weight models served by **Ollama** on an **8–12 GB NVIDIA GPU**, behind one **LLM gateway**,
with **synthetic** bank data and **mock** Elasticsearch / ITSM / CMDB / monitoring services. No production or customer data.

You build three tools, each ending in a measured scorecard:

| Use case | What you build | Labs |
|---|---|---|
| 1. **SOC Ticket Reviewer** | reviews SIEM tickets against Elasticsearch evidence and playbooks, resists prompt injection; v1 agent → fine-tuned, harnessed agent team | 1.6, 2.6 |
| 2. **Incident triage** | turns an alarm storm into prioritised incidents, then plans/executes read-only diagnostics and proposes changes for human approval | 3.1, 3.2 |
| 3. **AI Usage Monitor** | usage, capacity, runaway agents, acceptable use, shadow AI — privacy-by-design | 3.3 |

## Quick start

```bash
# 1. once
./scripts/setup.sh                       # venv + packages + synthetic data   (Windows: scripts\setup.ps1)
source .venv/bin/activate

# 2. models (re-runnable, resumes, works with mirrors - see --help)
ollama serve &                           # or the Ollama app / systemd service
python scripts/download_models.py        # auto-detects 8 GB vs 12 GB and pulls the right set

# 3. every session
python scripts/start_services.py         # mock Elasticsearch :9200, bank APIs :8100, LLM gateway :4000
jupyter lab labs/                        # open 00_environment_check.ipynb first
```

GPU extras (lab 1.1 model internals, 1.4 cross-encoder reranker, 2.2 fine-tuning — Linux/WSL2):
`WITH_GPU_EXTRAS=1 ./scripts/setup.sh` (install the right `torch` for your CUDA first — see `requirements-finetune.txt`).

## The labs

| # | Notebook | Topic |
|---|---|---|
| 0 | `00_environment_check` | GPU, models, gateway, services |
| 1.1 | `1.1_how_llms_work` | tokens, next-token probabilities, attention, KV cache, needle-in-a-haystack, hallucination, injected text |
| 1.2 | `1.2_choosing_serving_models` | licences, memory math, benchmark, bandwidth-bound decode, MoE, DGX Spark sizing, reasoning mode, concurrency, vLLM |
| 1.3 | `1.3_elasticsearch_data_layer` | Query DSL, aggregations, ES\|QL, timelines, vector search, read-only tools over **MCP** |
| 1.4 | `1.4_rag_and_evaluation` | chunking, embeddings, BM25/kNN/hybrid (RRF)/rerank, **document-level security**, citations, RAG evaluation |
| 1.5 | `1.5_context_engineering` | context anatomy, context rot, output shaping, compaction, notes, just-in-time retrieval, prompt caching |
| 1.6 | `1.6_uc1_soc_reviewer_v1` | **UC1 part 1**: agent loop, baseline scorecard, planted prompt injections, layered defences |
| 2.1 | `2.1_finetuning_decisions_data` | prompt vs RAG vs fine-tune, dedup, **PII removal**, label QA, **distillation**, dataset card, LoRA/QLoRA math |
| 2.2 | `2.2_finetuning_lab` | **QLoRA with Unsloth**, evaluation vs base and large model, model card, GGUF → Ollama, versioning & rollback |
| 2.3 | `2.3_agent_harnesses` | permissions, sandbox, compaction, sub-agents, skills; **LangGraph**; **Deep Agents**; NemoClaw |
| 2.4 | `2.4_skills_memory_protocols` | writing skills, reviewed memory (poisoning), checkpoints & time-travel, **MCP** server + tool poisoning, **A2A** |
| 2.5 | `2.5_multiagent_guardrails` | supervisor / plan-and-execute / handoff measured; guardrails mapped to **OWASP LLM 2025 + Agentic 2026**, attacked |
| 2.6 | `2.6_uc1_soc_review_team` | **UC1 part 2**: routed, skilled, fine-tuned, reviewed agent team vs Day-1 baseline |
| 3.1 | `3.1_uc2_alarm_correlation` | **UC2 part 1**: dedup, maintenance, topology-aware root cause, ITIL priority, ticket linking, NOC dashboard |
| 3.2 | `3.2_uc2_triage_team` | **UC2 part 2**: plan-and-execute diagnostics in parallel, change proposal, **human approval**, durable workflow |
| 3.3 | `3.3_uc3_ai_usage_monitor` | **UC3**: pseudonymisation, k-anonymity, capacity forecast, runaway detection, acceptable use, shadow AI |
| 3.4 | `3.4_eval_redteam_supplychain` | outcome vs trajectory, judge calibration, red-teaming, **supply chain** (LiteLLM 2026 case), final demo |

Module 3.5 (DGX Spark) is theory; its sizing exercises are in lab 1.2.

`labs/` contains the exercise versions (cells marked **✍️ Exercise** raise `NotImplementedError` until you complete them);
`solutions/` contains the complete notebooks. Sources are in `src_notebooks/` (jupytext) — rebuild both with
`python scripts/build_notebooks.py`.

## What runs where

```
notebook ─► labkit ─► LLM gateway :4000 ─► Ollama :11434 ─► GPU
               │        (usage log, quotas, model allow-list, prompt privacy)
               ├─► Elasticsearch mock :9200   logs-auth/endpoint/proxy/email, alarms-infra, kb-docs, ai-gateway-logs, gpu-metrics
               ├─► bank APIs :8100            /itsm /change /monitoring /cmdb /diag /ti /directory   (Swagger: /docs)
               ├─► MCP server (stdio/HTTP)    mockstack/mcp_es_server.py  (read-only ES tools)
               └─► A2A agents                 mockstack/a2a_min.py
```

| Folder | Content |
|---|---|
| `labkit/` | helper library: LLM client, ES client, bank API client, tools + agent loop, harness, guards, PII, RAG, scoring, visuals |
| `mockstack/` | Elasticsearch-compatible mock (Query DSL, aggregations, kNN, ES\|QL subset, DLS, read-only API keys), bank APIs, gateway, MCP server, A2A |
| `data/generate_data.py` | deterministic generator for all synthetic data (`--seed` for a different dataset) |
| `config/models.yaml` | model per role and GPU profile (`gpu12`, `gpu8`, `cpu`) — edit to swap models |
| `skills/` | SOC/NOC skills (SKILL.md);  `skills_untrusted/` a malicious example for lab 3.4 |
| `results/` | scorecards written by the labs (compared on Day 2 and in the final demo) |
| `tests/` | `fake_ollama.py` (dry runs without GPU) and `run_notebooks.py` (executes every notebook) |

## Models

`config/models.yaml` maps roles to models. Defaults:

| Role | 12 GB (`gpu12`) | 8 GB (`gpu8`) |
|---|---|---|
| main (agents, tool calling) | qwen3:8b | qwen3:4b |
| small (classifier, sub-agents) | qwen3:1.7b | qwen3:1.7b |
| embed | nomic-embed-text | nomic-embed-text |
| guard | llama-guard3:1b | llama-guard3:1b |
| MoE comparison | granite3.1-moe:3b | granite3.1-moe:3b |
| compare set (lab 1.2) | + qwen3:4b, llama3.2:3b, gemma3:4b | |
| fine-tuning base (HF) | Qwen2.5-1.5B-Instruct 4-bit | same |

Force a profile with `LAB_PROFILE=gpu8`, override one role with e.g. `LAB_MODEL_MAIN=llama3.1:8b`.

`scripts/download_models.py` options: `--profile`, `--only ollama|hf`, `--models <extra>`, `--registry <internal registry>`,
`--list`, `--lock` (record digests), `--verify` (prove identical weights). Mirrors: `OLLAMA_URL`, `HF_ENDPOINT`, `HF_HUB_OFFLINE=1`.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LAB_PROFILE` | auto | `gpu12`, `gpu8`, `cpu` |
| `LAB_USER` | OS user | your name in gateway logs (pseudonymised in lab 3.3) |
| `GATEWAY_URL` / `OLLAMA_URL` | `http://localhost:4000` / `:11434` | gateway / Ollama |
| `ES_URL` / `BANK_URL` | `http://localhost:9200` / `:8100` | mocks |
| `DIAG_LATENCY_SCALE` | `1.0` | speed of simulated diagnostics (0 = instant) |
| `VLLM_URL` | – | optional vLLM endpoint for lab 1.2 |

Recommended Ollama settings: `OLLAMA_NUM_PARALLEL=2`, `OLLAMA_KEEP_ALIVE=30m`; Ollama 0.12 or newer.

## Troubleshooting

| Symptom | Fix |
|---|---|
| a service is DOWN in lab 0 | `python scripts/start_services.py --status`, logs in `data/runtime/logs/` |
| `502 gateway cannot reach Ollama` | start `ollama serve`; check `OLLAMA_URL` |
| out of GPU memory | `LAB_PROFILE=gpu8`; `LLM().unload()` before lab 2.2; close other notebooks' kernels |
| first call is slow | the model is being loaded into VRAM (see `load_duration`) |
| `model not found` | `python scripts/download_models.py` (or `--models <name>`) |
| reset everything | `python scripts/start_services.py --stop`, delete `data/runtime/` and `results/`, start again |
| no GPU at all (rehearsal) | `python tests/fake_ollama.py` instead of Ollama — answers are meaningless, the plumbing is real |

All data is synthetic: people, IPs (RFC 5737 ranges), domains, tickets and logs are invented for this course.
