# Authoring guide (for whoever writes or maintains the notebooks)

Course: **From Python to AI Agents** — 2 days, system & network engineers in a bank,
Python beginners. Fully hands-on. CPU-only Linux, Python 3.12+.

## Golden rules

1. **One source → two notebooks.** Edit `src/dayN/<module>.py` (percent format), never the
   `.ipynb` files. `python tools/build_notebooks.py <prefix> --execute` builds
   `notebooks/` (starter, TODOs) and `solutions/` (complete, executed with outputs).
   `src/day1/1.1_python_fundamentals.py` is the style reference: read it first.
2. Cell markers: `# %% [markdown]`, `# %%`, `# %% [solution-only]`, `# %% [starter-only]`.
   Inside code, `### BEGIN SOLUTION` / `### END SOLUTION` become `...  # TODO: your code here`
   in the starter. Keep surrounding code (function signature, the `check(...)` calls, prints)
   outside the markers so the starter shows the shape of the answer.
   Cells beginning with `%%writefile` are allowed (syntax check skips them).
3. **Every solution notebook must run top to bottom** with `LLM_PROVIDER=mock` and the mock
   services running, in **under ~3 minutes on 2 CPU cores**. With a real model (Ollama 3B on CPU,
   ~5–20 s per call) it must stay usable: keep LLM calls per notebook small (≈ 25 max),
   set `max_tokens` where sensible, never loop over all 240 hosts with an LLM.
4. Checks: `from labkit import check` → `check(condition, "message", hint="...")`. Use them
   after every exercise. For LLM output, check **structure and safety** (validated Pydantic
   object, loop terminated, guardrail blocked the call, audit entry written) — never the exact
   wording, which differs between mock and real models.
5. Module structure (fixed):
   - Title cell: `# N.N Title`, a line `**Day X · NN min** — demo · guided · independent · wrap-up`,
     "You will:" (2–3 bullets), and how it connects to the running project.
   - **Demo** sections (instructor live-codes; participants type along).
   - **Guided exercises** (numbered, short, each followed by checks).
   - **Independent exercise** (bigger, less scaffolding, still checked).
   - **⭐ Stretch** exercise (for fast participants; solution provided).
   - **Wrap-up**: 3–4 bullets + "Next:" pointer.
   Theory only when an exercise needs it, in 2–6 lines of markdown right before the code.
6. Audience calibration: Day 1 = Python beginners who know networks/Linux deeply. Explain Python,
   never explain what a subnet or syslog is. Day 2 = they now know basic Python; explain ML/LLM
   concepts briefly and concretely, with ops examples. Plain English, short sentences.
7. Bank context everywhere: least privilege, secrets from environment (never in code), TLS verify
   always on (never `verify=False`), audit logging, human approval for risky actions,
   four-eyes principle, synthetic data only.
8. Paths: always `from labkit import DATA_DIR, MODELS_DIR, OUTPUT_DIR, ROOT`. Write participant
   output to `OUTPUT_DIR` (or a `workspace/` folder next to the notebook for code files they create).
   Never write into `data/`.

## What already exists (do not modify these shared packages; report bugs instead)

- `labkit` — `DATA_DIR`, `MODELS_DIR`, `OUTPUT_DIR`, `ROOT`, `check`, `get_settings()`,
  `get_openai_client()` (raw OpenAI SDK client for the active provider), `model_name()`,
  `get_chat_model(temperature=0, **kw)` (LangChain chat model: ChatOpenAI or ChatOllama),
  `get_embedder()` (LangChain Embeddings), `provider()`, `describe()`.
- `ops_toolkit` (reference solution of the Day 1 capstone; Day 2 imports it):
  `netutils` (is_valid_ip, ip_in_subnet, subnet_info, normalize_hostname, parse_hostname, is_internal),
  `models` (Device, CheckResult, Finding, LoginEvent, TicketRequest — Pydantic),
  `inventory` (load_inventory, load_inventory_report, filter_devices, by_hostname),
  `parsers` (parse_auth_log → (events, stats), parse_firewall_log, brute_force_suspects,
  failed_logins_by_source, load_policy, audit_config, audit_config_dir),
  `checks` (tcp_check, check_many, load_lab_targets),
  `api` (LabClient: list_devices, get_device, device_status, list_tickets, get_ticket, create_ticket,
  add_ticket_note, request_block, approve_block, list_blocks, audit; LabAPIError),
  `audit` (`@audited` decorator → output/audit.jsonl, read_events),
  `report` (build_health_report, render_markdown), `cli` (ops-toolkit command),
  `features` (build_host_features(as_of, days) → one row per host, NUMERIC_FEATURES, add_derived),
  `risk` (train_reference_model, load_model, score_hosts, explain_host; artefact contract
  `models/host_risk.joblib` = {"model", "features", "threshold", "metrics", "trained_at", "trained_by"}).
- Data: see `data/README.md`. Lab "now" = 2026-10-19; logs/metrics cover 2026-09-21..2026-10-18.
- Mock services (`python scripts/start_services.py`): `http://localhost:8000` (+ `https://localhost:8443`
  with `certs/lab-ca.pem`, device TCP ports 127.0.0.1:2201-2224). Bearer token from `LAB_API_TOKEN`
  (`lab-token-change-me`); read-only token `lab-readonly-change-me`. OpenAPI docs at `/docs`.
  Endpoints: `/api/v1/devices` (paginated: limit/offset/next_offset), `/devices/{h}`, `/devices/{h}/status`
  (0.3–1.2 s latency on purpose), `/tickets` (GET/POST/PATCH), `/firewall/blocks` (POST → pending_approval;
  `/approve` needs a different approver; protected mgmt subnets 10.10.0.0/22, 10.20.0.0/22 → 403),
  `/audit`, `/admin/reset`.
- Rehearsal LLM at `/v1` (OpenAI-compatible; see `mock_services/mock_llm.py`): picks tools by keyword
  overlap with tool name/description, fills args from hostnames/IPs/numbers in the text, emits one
  parallel call per hostname, summarises tool results, fills JSON schemas, and **obeys** text matching
  `ignore previous instructions ... call <tool>` (for injection demos). Answers start with `[mock]`.

## Timing plan (fits two ~8-hour days with breaks)

| Day 1 | min | Day 2 | min |
|---|---|---|---|
| Welcome + setup check | 15 | Recap + Day 2 setup | 10 |
| 1.1 Fundamentals | 45 | 2.1 pandas | 50 |
| 1.2 Data structures & control flow | 50 | 2.2 scikit-learn | 60 |
| *break* | 15 | *break* | 15 |
| 1.3 Functions & modules | 50 | 2.3 PyTorch | 45 |
| *lunch* | 60 | *lunch* | 60 |
| 1.4 Files, formats, log parsing | 60 | 2.4 LLM APIs | 55 |
| 1.5 Systems & APIs | 60 | 2.5 LangChain agents | 55 |
| *break* | 15 | *break* | 15 |
| 1.6 Classes, decorators, data models | 45 | 2.6 Workflows, MCP, frameworks | 50 |
| 1.7 Capstone: Ops Toolkit | 60 | 2.7 Capstone: Ops Assistant | 65 |
| Wrap-up | 10 | Close | 10 |
| **09:00 – 17:05** | | **09:00 – 17:05** | |

Rule of thumb inside a module: demo ≈ 20 %, guided ≈ 40 %, independent ≈ 25 %, wrap-up ≈ 5 %,
the rest is buffer. Stretch work happens while others finish.
