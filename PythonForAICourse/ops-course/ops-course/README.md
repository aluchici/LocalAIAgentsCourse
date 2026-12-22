# From Python to AI Agents — lab kit

Two fully hands-on days that take system and network engineers in a bank from Python
beginners to building ML models and a controlled, auditable AI agent.

Everything runs on a **CPU-only Linux** machine with **Python 3.12+**, against **synthetic,
bank-safe data** and **mock services** — no real systems are touched.

## What's in the box

```
requirements.txt        one requirements file for the whole course
.env.example            LLM / embedding / lab API settings (copy to .env)
notebooks/day1|day2/    STARTER notebooks (participants work here; exercises have TODOs)
solutions/day1|day2/    SOLUTION notebooks (complete, pre-executed with outputs)
src/day1|day2/          single source of each module (starter + solution are built from it)
data/                   synthetic datasets (see data/README.md), regenerate with scripts/generate_data.py
labkit/                 lab plumbing: paths, LLM switch (mock | ollama | openai), embeddings, check()
ops_toolkit/            reference solution of the Day 1 capstone; Day 2 builds on it
mock_services/          FastAPI inventory / ticketing / firewall APIs + rehearsal LLM
mcp_servers/            MCP server exposing read-only ops tools (module 2.6)
scripts/                generate_data, start_services, check_env, make_certs, cache_embedding_model
tools/build_notebooks.py  rebuild + execute notebooks from src/
tests/                  pytest suite for the reference toolkit
AUTHORING.md            conventions for anyone editing the material
```

## Agenda and timings

| Day 1 — Python for engineers | min | Day 2 — Python for ML and AI agents | min |
|---|---|---|---|
| 09:00 Welcome, lab check | 15 | 09:00 Recap, Day 2 setup | 10 |
| 1.1 Python fundamentals with network data | 45 | 2.1 Data analysis with pandas | 50 |
| 1.2 Data structures and control flow | 50 | 2.2 Machine learning with scikit-learn | 60 |
| *Break* | 15 | *Break* | 15 |
| 1.3 Functions and modules | 50 | 2.3 Deep learning with PyTorch | 45 |
| *Lunch* | 60 | *Lunch* | 60 |
| 1.4 Files, formats and log parsing | 60 | 2.4 LLM APIs: prompts, structured output, tool calling | 55 |
| 1.5 Talking to systems and APIs | 60 | 2.5 Building agents with LangChain | 55 |
| *Break* | 15 | *Break* | 15 |
| 1.6 Classes, decorators and data models | 45 | 2.6 Controlled workflows, MCP, other frameworks | 50 |
| 1.7 Capstone: the Ops Toolkit | 60 | 2.7 Capstone: the Ops Assistant | 65 |
| Wrap-up | 10 | Close | 10 |
| **ends ≈ 17:05** | | **ends ≈ 17:05** | |

Each module: short live-coding **demo** → **guided** exercises → **independent** exercise →
**⭐ stretch** for fast participants → wrap-up. Every exercise ends with a `check(...)` that
prints ✅ or a hint. If someone falls behind, they open the solution notebook for that
module and continue; Day 2 imports the reference `ops_toolkit`, so everybody starts Day 2 equal.

## Lab setup (do this before Day 1)

```bash
# 1. Environment (inside the dev container / VDI image / JupyterHub user env)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # or your mirror
pip install -e .

# 2. Data, certificates, settings
python scripts/generate_data.py          # deterministic; already included
python scripts/make_certs.py             # lab CA for the TLS exercise
cp .env.example .env                     # then edit LLM / embedding settings

# 3. Offline embedding model (once, from the internal mirror)
HF_ENDPOINT=https://<your-hf-mirror> python scripts/cache_embedding_model.py

# 4. Start the mock services (keep this terminal open all day)
python scripts/start_services.py

# 5. Verify
python scripts/check_env.py              # must print READY
pytest -q                                # reference toolkit tests
```

Then `jupyter lab` and open `notebooks/day1/1.1_python_fundamentals.ipynb`.

### Choosing the LLM backend (`.env`)

| `LLM_PROVIDER` | Use when | Notes |
|---|---|---|
| `ollama` | local open-weight model on the CPU instance | `ollama pull qwen2.5:3b` (good tool calling for its size). Expect 5–20 s per call on CPU; ≥ 8 GB RAM. `llama3.2:3b` is an alternative. |
| `openai` | the bank's approved OpenAI-compatible gateway | set `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`, and `OPENAI_CA_BUNDLE` for the corporate CA |
| `mock` | dry-runs, CI, or when the endpoint is down | rule-based rehearsal model served by the mock services; answers start with `[mock]`; it deliberately falls for prompt injection so the defences can be shown |

Embeddings (`EMBED_PROVIDER`): `sentence_transformers` (recommended, cached offline in
`models/all-MiniLM-L6-v2`), `ollama` (`nomic-embed-text`), `openai`, or `hashing`
(no model, keyword-level; automatic fallback if the cached model is missing).

Every notebook works with every backend: they only use `labkit.get_openai_client()`,
`labkit.get_chat_model()` and `labkit.get_embedder()`.

### Sizing the CPU instance

- Day 1 and 2.1–2.3: 2 vCPU / 4 GB per participant is plenty (every solution runs in < 3 min).
- With a shared Ollama server: serve the model from one larger host (e.g. 16 vCPU / 32 GB)
  and point everyone's `OLLAMA_BASE_URL` at it; set `OLLAMA_NUM_PARALLEL` to the group size.
  A 3B model per laptop needs ≈ 4 GB RAM extra and is slow but workable.

## Instructor notes

- **Dry-run** the whole course with `LLM_PROVIDER=mock`:
  `python tools/build_notebooks.py --execute` rebuilds every notebook and runs all solutions.
- Rebuild after editing a module: `python tools/build_notebooks.py 2.4` (prefix match).
  Never edit `.ipynb` files directly — edit `src/`.
- Reset the mock API state (tickets, firewall blocks) between groups:
  `curl -X POST -H "Authorization: Bearer $LAB_API_TOKEN" localhost:8000/api/v1/admin/reset`
  (or restart `start_services.py`).
- Module 2.2 overwrites `models/host_risk.joblib` with the participant's model; the agent
  modules load whatever is there. `python -c "from ops_toolkit.risk import train_reference_model as t; t()"`
  restores the reference model.
- The injection samples in `data/injection/` are kept out of the runbook corpus on purpose;
  modules 2.4, 2.5 and 2.7 add them deliberately.
- Lab "now" is **2026-10-19** (end of the 4-week log window), so results are reproducible.
