# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 0 — Environment check
#
# **Goal:** make sure every part of the lab stack works *before* we start.
#
# ```
#   notebook ──► labkit ──► LLM gateway :4000 ──► Ollama :11434 ──► GPU
#                  │
#                  ├──► Elasticsearch mock :9200   (security logs, alarms, knowledge base)
#                  └──► Bank tool APIs :8100       (ITSM, CMDB, monitoring, diagnostics, change, TI, directory)
# ```
#
# Every model call in this course goes through **one gateway**. That is how a bank keeps control over
# AI usage: one place for logging, quotas, model allow-lists and privacy controls. On Day 3 we analyse
# the gateway logs in the AI Usage Monitor (including the traffic *you* generate this week).
#
# If something is red below: run `python scripts/start_services.py` and `ollama serve` in a terminal.

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

from labkit import CFG, LLM, ES, Bank, check
print(CFG)
status = check()

# %% [markdown]
# ## 1. GPU
# `nvidia-smi` shows the card, its memory and what is using it. Ollama loads models into this memory (VRAM).

# %%
import subprocess, shutil
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
                          "--format=csv"], capture_output=True, text=True).stdout)
else:
    print("nvidia-smi not found - running on CPU (profile 'cpu'). Labs work, but slowly.")
try:
    import torch
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except ImportError:
    print("torch not installed (only needed for labs 1.1, 1.4 reranking and 2.2 fine-tuning)")

# %% [markdown]
# ## 2. Models
# The profile decides which model plays which role. Missing models? Run `python scripts/download_models.py`.

# %%
import pandas as pd
llm = LLM(app="lab-0")
installed = {m["name"] for m in llm.tags()}
need = sorted({v for k, v in CFG.models.items() if k != "compare"} | set(CFG.models["compare"]))
pd.DataFrame([{"model": m, "installed": "✅" if (m in installed or f"{m}:latest" in installed) else "❌ missing",
               "roles": ", ".join(k for k, v in CFG.models.items() if v == m or (isinstance(v, list) and m in v))} for m in need])

# %% [markdown]
# ## 3. First call through the gateway
# Look at the numbers Ollama returns: they explain *where the time goes* (we use them all week).

# %%
r = llm.chat([{"role": "user", "content": "Say hello to a bank SOC team in Romanian and in English, one line each."}])
print(r["message"]["content"])
print(f"""
model                 {r['model']}
load time             {r.get('load_duration', 0) / 1e9:6.2f} s   (first call loads weights into VRAM)
prompt tokens         {r.get('prompt_eval_count')}  in {r.get('prompt_eval_duration', 0) / 1e9:.2f} s  (prefill)
generated tokens      {r.get('eval_count')}  in {r.get('eval_duration', 0) / 1e9:.2f} s  (decode)
decode speed          {r.get('eval_count', 0) / max(r.get('eval_duration', 1) / 1e9, 1e-9):6.1f} tokens/s
wall clock            {r['latency_s']:6.2f} s""")

# %% [markdown]
# The gateway wrote a usage record. Note that the prompt is stored as a **hash**, not as text (privacy by default).

# %%
import json
from labkit import RUNTIME
rows = (RUNTIME / "gateway_usage.jsonl").read_text().splitlines()
print(json.dumps(json.loads(rows[-1]), indent=2))

# %% [markdown]
# ## 4. Data services
# The Elasticsearch mock speaks the real Elasticsearch REST API (Query DSL, aggregations, kNN, ES|QL subset).

# %%
es = ES()
es.indices()

# %%
bank = Bank()
t = bank.tickets("SOC", limit=1)[0]
print(json.dumps(t, indent=2))
print(bank.diag("ping", "core-app-01"))

# %% [markdown]
# ## 5. What is loaded in VRAM right now?

# %%
pd.DataFrame([{"model": m["name"], "VRAM GB": round(m.get("size_vram", 0) / 1e9, 2), "context": m.get("context_length"),
               "expires": m.get("expires_at")} for m in llm.ps()])

# %% [markdown]
# ### ✅ Ready
# | Problem | Fix |
# |---|---|
# | gateway / ES / bank APIs DOWN | `python scripts/start_services.py` (logs in `data/runtime/logs/`) |
# | Ollama DOWN | `ollama serve` (Linux) or start the Ollama app |
# | model missing | `python scripts/download_models.py` |
# | out of GPU memory | `LAB_PROFILE=gpu8` before starting Jupyter, or unload models: `llm.unload()` |
# | very slow first call | normal: the model is being loaded into VRAM |
