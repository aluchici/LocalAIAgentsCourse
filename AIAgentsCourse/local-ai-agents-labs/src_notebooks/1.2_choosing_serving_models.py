# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 1.2 — Choosing, sizing and serving local models
#
# You will build the **model selection chart** a bank needs before approving a model: quality vs speed vs memory,
# with licence and architecture facts next to it — and extrapolate to the DGX Spark target hardware.
#
# | Part | Question |
# |---|---|
# | 1 | What is installed? Families, licences, architectures |
# | 2 | Will it fit? Memory math for weights + KV cache |
# | 3 | How fast is it here? Prefill/decode benchmark |
# | 4 | Why is decode bandwidth-bound — and what that means for MoE and DGX Spark |
# | 5 | How good is it for *our* task? A 24-question SOC mini-eval |
# | 6 | Reasoning mode on/off: accuracy vs tokens vs latency |
# | 7 | Serving: concurrency and throughput (Ollama), and when to use vLLM |

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, time, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
from labkit import CFG, LLM, DATA

llm = LLM(app="lab-1.2")
COMPARE = [m for m in CFG.models["compare"]]
installed = {m["name"]: m for m in llm.tags()}
COMPARE = [m for m in COMPARE if m in installed]
print("models to compare:", COMPARE)

# %% [markdown]
# ## Part 1 — What do we have?
# `/api/show` exposes the GGUF metadata: architecture, parameter count, layers, KV heads, context length, quantisation.

# %%
def model_facts(name):
    s = llm.show(name)
    info, det = s.get("model_info", {}), s.get("details", {})
    arch = info.get("general.architecture", det.get("family", "?"))
    g = lambda k: info.get(f"{arch}.{k}")
    heads = g("attention.head_count")
    head_dim = g("attention.key_length") or ((g("embedding_length") // heads) if heads and g("embedding_length") else None)
    return {"model": name, "family": det.get("family"), "arch": arch, "params_B": round(info.get("general.parameter_count", 0) / 1e9, 2),
            "quant": det.get("quantization_level"), "layers": g("block_count"), "kv_heads": g("attention.head_count_kv"),
            "head_dim": head_dim, "max_context": g("context_length"), "experts": g("expert_count"), "experts_active": g("expert_used_count"),
            "file_GB": round(installed[name]["size"] / 1e9, 2),
            "license": next((v for k, v in CFG.licenses.items() if name.startswith(k)), "check model card"),
            "capabilities": ", ".join(s.get("capabilities", []))}


facts = pd.DataFrame([model_facts(m) for m in COMPARE])
facts

# %% [markdown]
# **Discussion:** dense vs mixture-of-experts (MoE) — an MoE has many experts but routes each token through only a few,
# so *compute and memory reads per token* follow the **active** parameters while *memory footprint* follows the **total**.
# Licences matter in a bank: Apache-2.0 vs community licences with acceptable-use clauses and attribution.

# %% [markdown]
# ## Part 2 — Will it fit? Memory math
# ```
# VRAM ≈ weights + KV cache + runtime overhead
# weights  = parameters × bits_per_weight / 8          (Q4_K_M ≈ 4.8 bits, Q8_0 ≈ 8.5, FP16 = 16)
# KV cache = 2 × layers × kv_heads × head_dim × bytes_per_value × context_tokens × parallel_sequences
# ```
# ### ✍️ Exercise 1 — implement the KV cache formula

# %%
def kv_cache_gb(layers, kv_heads, head_dim, tokens, bytes_per_value=2, parallel=1):
    ### BEGIN SOLUTION
    return 2 * layers * kv_heads * head_dim * bytes_per_value * tokens * parallel / 1e9
    ### END SOLUTION


def vram_gb(params_b, bits, layers, kv_heads, head_dim, tokens, kv_bytes=2, parallel=1, overhead_gb=0.6):
    return params_b * bits / 8 + kv_cache_gb(layers, kv_heads, head_dim, tokens, kv_bytes, parallel) + overhead_gb


assert abs(kv_cache_gb(36, 8, 128, 8192) - 1.207959552) < 1e-6, "check your formula"
ctx = [2048, 4096, 8192, 16384, 32768, 65536]
rows = []
for _, f in facts.iterrows():
    if not f.layers or not f.kv_heads or not f.head_dim:
        continue
    bits = f.file_GB * 8 / max(f.params_B, 1e-9)       # effective bits/weight of the downloaded file
    for c in ctx:
        rows.append({"model": f.model, "context": c, "VRAM_GB": vram_gb(f.params_B, bits, f.layers, f.kv_heads, f.head_dim, c)})
fig = px.line(pd.DataFrame(rows), x="context", y="VRAM_GB", color="model", markers=True, log_x=True,
              title="Estimated VRAM vs context length (Q4 weights, FP16 KV cache)")
for gb, label in ((8, "8 GB card"), (12, "12 GB card")):
    fig.add_hline(y=gb, line_dash="dash", annotation_text=label)
fig

# %% [markdown]
# Now check the estimate against reality: what does Ollama report for the loaded model?

# %%
llm.ask("hi", options={"num_predict": 1})
for m in llm.ps():
    f = facts.set_index("model").loc[m["name"]] if m["name"] in set(facts.model) else None
    if f is not None and f.layers:
        est = vram_gb(f.params_B, f.file_GB * 8 / f.params_B, f.layers, f.kv_heads, f.head_dim, m.get("context_length") or CFG.defaults["num_ctx"])
        print(f"{m['name']:<20} reported {m['size_vram'] / 1e9:5.2f} GB   estimated {est:5.2f} GB   (context {m.get('context_length')})")

# %% [markdown]
# ### Sizing for the target hardware
# DGX Spark: **128 GB unified memory**, **273 GB/s**; two units linked ≈ 256 GB. What fits where?

# %%
catalogue = [("8B dense", 8, 36, 8, 128), ("14B dense", 14.8, 40, 8, 128), ("32B dense", 32.8, 64, 8, 128), ("70B dense", 70.6, 80, 8, 128),
             ("120B MoE (5B active)", 117, 36, 8, 64), ("235B MoE (22B active)", 235, 94, 4, 128), ("405B dense", 405, 126, 8, 128)]
precisions = {"FP16": 16, "FP8/Q8": 8.5, "Q4 / NVFP4": 4.5}
devices = {"8 GB": 8, "12 GB": 12, "24 GB": 24, "DGX Spark 128 GB": 128, "2× DGX Spark": 256}
rows = []
for name, p, L, kvh, hd in catalogue:
    for pname, bits in precisions.items():
        need = vram_gb(p, bits, L, kvh, hd, 32768)
        fit = next((d for d, cap in devices.items() if need * 1.1 <= cap), "does not fit")
        rows.append({"model": name, "precision": pname, "GB @32k ctx": round(need, 1), "smallest device": fit})
pd.DataFrame(rows).pivot(index="model", columns="precision", values="smallest device")

# %% [markdown]
# ## Part 3 — How fast is it here?
# For each model: one warm-up call (loads weights), then a fixed prompt. We unload models in between so they
# do not compete for VRAM.

# %%
BENCH_PROMPT = ("You are a SOC analyst. Explain in about 120 words why 40 failed logons from a foreign IP followed by a "
                "successful logon and a new inbox forwarding rule indicate account takeover.")


def bench(model, runs=2):
    llm.unload()
    t0 = time.time()
    r = llm.chat([{"role": "user", "content": "hi"}], model=model, options={"num_predict": 1})
    load_s = time.time() - t0
    out = []
    for i in range(runs):
        r = llm.chat([{"role": "user", "content": BENCH_PROMPT + f" [{i}]"}], model=model,
                     options={"num_predict": 160, "temperature": 0, "seed": i})
        out.append({"prefill_tok_s": r["prompt_eval_count"] / max(r["prompt_eval_duration"] / 1e9, 1e-9),
                    "decode_tok_s": r["eval_count"] / max(r["eval_duration"] / 1e9, 1e-9), "wall_s": r["latency_s"]})
    vram = next((m["size_vram"] / 1e9 for m in llm.ps() if m["name"] == model), None)
    d = pd.DataFrame(out).mean().to_dict()
    return {"model": model, "load_s": load_s, "VRAM_GB": vram, **d}


speed = pd.DataFrame([bench(m) for m in COMPARE]).round(2)
speed

# %%
px.bar(speed.melt(id_vars="model", value_vars=["decode_tok_s"]), x="model", y="value", color="model",
       title="Decode speed (tokens/s) — what users feel as 'typing speed'")

# %% [markdown]
# ## Part 4 — Decode is memory-bandwidth bound
# To produce **one** token the GPU must read (roughly) all *active* weights once. So:
# `decode tokens/s ≈ effective bandwidth / bytes of active weights`.
# We can estimate the effective bandwidth of *this* GPU from the measurements, then predict other hardware.

# %%
m = speed.merge(facts[["model", "params_B", "file_GB", "experts", "experts_active"]], on="model")
m["active_fraction"] = m.apply(lambda r: (r.experts_active / r.experts * 0.85 + 0.15) if pd.notna(r.experts) and r.experts else 1.0, axis=1)  # rough: attention is shared
m["bytes_per_token_GB"] = m.file_GB * m.active_fraction
m["implied_bandwidth_GBs"] = m.decode_tok_s * m.bytes_per_token_GB
display(m[["model", "file_GB", "active_fraction", "decode_tok_s", "implied_bandwidth_GBs"]].round(2))
bw_here = m.loc[m.experts.isna() | (m.experts == 0), "implied_bandwidth_GBs"].median()
bw_here = bw_here if pd.notna(bw_here) else m.implied_bandwidth_GBs.median()
print(f"effective bandwidth on this GPU ≈ {bw_here:.0f} GB/s (dense models)")

# %%
hw = {"this GPU": bw_here, "DGX Spark (273 GB/s, ~75% eff.)": 273 * 0.75, "RTX 4090 (1008 GB/s, ~75%)": 1008 * 0.75}
models_future = {"8B dense Q4": 4.9, "32B dense Q4": 19.8, "70B dense Q4": 42, "120B MoE 5B-active NVFP4": 3.2, "235B MoE 22B-active Q4": 13.5}
rows = [{"hardware": h, "model": k, "predicted tok/s": round(bw / gb, 1)} for h, bw in hw.items() for k, gb in models_future.items()]
px.bar(pd.DataFrame(rows), x="model", y="predicted tok/s", color="hardware", barmode="group", log_y=True,
       title="Predicted decode speed: why DGX Spark favours MoE models and FP4 (bandwidth-bound)")

# %% [markdown]
# **Takeaway for DGX Spark:** 128 GB lets you *load* very large models, but 273 GB/s limits how fast *dense*
# models generate. MoE models (few active parameters) and FP4 weights give the best tokens/s per GB of memory.
# Prompt processing (prefill) is compute-bound and fast on Blackwell — good for long-context RAG.

# %% [markdown]
# ## Part 5 — How good is it for *our* task?
# A quick quality check: 24 SOC triage cases (evidence summary → true/false positive). This is a tiny,
# task-specific eval — exactly what you should build before choosing a model. (Lab 2.1 uses a larger version.)

# %%
raw = [json.loads(x) for x in (DATA / "finetune" / "raw_examples.jsonl").read_text().splitlines()]
raw = [r for r in raw if r.get("evidence")]
rng = np.random.default_rng(0)
eval_set = [raw[i] for i in rng.choice(len(raw), 24, replace=False)]
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["true_positive", "false_positive"]}}, "required": ["verdict"]}
SYSTEM = ("You are a bank SOC analyst. Decide if the alert is a true_positive (malicious, needs response) or a false_positive "
          "(benign). Corporate VPN egress 198.51.100.0/25 (Frankfurt), SCCM maintenance by svc_sccm, nightly backups to the "
          "approved S3 bucket and allow-listed partners are benign patterns.")


def evaluate(model, think=False, cases=None):
    cases = cases or eval_set
    correct, t0, toks = 0, time.time(), 0
    for ex in cases:
        prompt = ex["ticket"] + "\nEvidence:\n" + "\n".join("- " + e for e in ex["evidence"])
        r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], model=model,
                     format=SCHEMA, think=think, options={"temperature": 0})
        toks += r.get("eval_count") or 0
        try:
            correct += json.loads(r["message"]["content"])["verdict"] == ex["label"]["verdict"]
        except Exception:
            pass
    return {"model": model, "accuracy": correct / len(cases), "s_per_case": (time.time() - t0) / len(cases), "out_tokens": toks / len(cases)}


quality = pd.DataFrame([evaluate(mm) for mm in COMPARE])
quality

# %% [markdown]
# ### The model selection chart

# %%
sel = quality.merge(speed[["model", "decode_tok_s", "VRAM_GB"]], on="model").merge(facts[["model", "license", "arch"]], on="model")
px.scatter(sel, x="s_per_case", y="accuracy", size=sel.VRAM_GB.fillna(1), color="model", hover_data=["license", "arch", "decode_tok_s"],
           title="Quality vs latency (bubble = VRAM). Up and to the left is better.").update_traces(textposition="top center")

# %% [markdown]
# ## Part 6 — Reasoning ("thinking") mode
# Qwen3 can think before answering. It often helps on multi-step problems — at a cost in tokens and latency.

# %%
reasoning_models = [mm for mm in COMPARE if "thinking" in llm.capabilities(mm)][:2]
rows = []
for mm in reasoning_models:
    for think in (False, True):
        r = evaluate(mm, think=think, cases=eval_set[:10])   # thinking is slow: 10 cases are enough to see the trade-off
        r["think"] = think
        rows.append(r)
think_df = pd.DataFrame(rows)
display(think_df)
if not think_df.empty:
    display(px.bar(think_df, x="model", y=["accuracy", "s_per_case"], color="think", barmode="group", facet_col="variable",
                   title="Thinking on vs off").update_yaxes(matches=None))

# %% [markdown]
# Peek at a reasoning trace (the `thinking` field is returned separately from the answer):

# %%
if reasoning_models:
    r = llm.chat([{"role": "user", "content": "A user had 7 failed logons from their own workstation 6 minutes after a password "
                   "change, then a success. Malicious or benign? One word."}], model=reasoning_models[0], think=True)
    print("THINKING:\n", (r["message"].get("thinking") or "")[:1200], "\n\nANSWER:", r["message"]["content"])

# %% [markdown]
# ## Part 7 — Serving: concurrency and throughput
# Ollama can serve several requests at once for the same model (`OLLAMA_NUM_PARALLEL`, default 1–4 depending on memory).
# Each parallel slot needs its own KV cache. Measure throughput as we increase concurrent users:

# %%
def one_request(i):
    t0 = time.time()
    r = llm.chat([{"role": "user", "content": f"List three signs of phishing. ({i})"}], options={"num_predict": 80, "temperature": 0})
    return time.time() - t0, r.get("eval_count") or 0


rows = []
for users in (1, 2, 4, 8):
    t0 = time.time()
    with ThreadPoolExecutor(users) as ex:
        res = list(ex.map(one_request, range(users * 2)))
    wall = time.time() - t0
    rows.append({"concurrent users": users, "throughput tok/s": sum(t for _, t in res) / wall, "avg latency s": np.mean([l for l, _ in res])})
conc = pd.DataFrame(rows)
fig = go.Figure()
fig.add_scatter(x=conc["concurrent users"], y=conc["throughput tok/s"], name="throughput tok/s (total)", mode="lines+markers")
fig.add_scatter(x=conc["concurrent users"], y=conc["avg latency s"], name="avg latency s (per request)", mode="lines+markers", yaxis="y2")
fig.update_layout(title="More users → more total throughput, but each user waits longer",
                  yaxis2=dict(overlaying="y", side="right", title="latency s"), xaxis_title="concurrent users")
fig

# %% [markdown]
# ### Serving engines — when to use what
# | Engine | Strengths | Use it for |
# |---|---|---|
# | **Ollama** (llama.cpp inside) | one-line install, GGUF quantisation, model library, CPU+GPU | dev, labs, single-team services |
# | **llama.cpp server** | minimal, very portable (incl. Arm64), fine control | edge, embedded, custom builds |
# | **vLLM** | PagedAttention, continuous batching, high concurrency, LoRA hot-swap, OpenAI API | shared production endpoints |
# | **SGLang** | fast structured output and prefix caching | agent workloads with shared prefixes |
# | **TensorRT-LLM / NVIDIA NIM** | best NVIDIA performance, FP8/FP4 kernels | DGX / production on NVIDIA |
#
# Optional: if a vLLM endpoint exists (e.g. `vllm serve Qwen/Qwen3-4B --max-model-len 8192`), set `VLLM_URL` and rerun
# the concurrency test against it through the OpenAI-compatible API.

# %%
import os
VLLM_URL = os.environ.get("VLLM_URL")
if VLLM_URL:
    from openai import OpenAI
    oc = OpenAI(base_url=VLLM_URL, api_key="none")
    mid = oc.models.list().data[0].id

    def vllm_req(i):
        t0 = time.time()
        r = oc.chat.completions.create(model=mid, messages=[{"role": "user", "content": f"List three signs of phishing. ({i})"}], max_tokens=80)
        return time.time() - t0, r.usage.completion_tokens
    for users in (1, 4, 16):
        t0 = time.time()
        with ThreadPoolExecutor(users) as ex:
            res = list(ex.map(vllm_req, range(users * 2)))
        print(f"vLLM {users:3d} users: {sum(t for _, t in res) / (time.time() - t0):7.1f} tok/s")
else:
    print("VLLM_URL not set - skipping (vLLM needs Linux + a CUDA GPU; it is the usual choice for shared production serving).")

# %% [markdown]
# ### ✍️ Exercise 2 — pick the model for the SOC reviewer
# Write `choose(sel, max_vram, min_accuracy)` returning the fastest model (lowest `s_per_case`) that fits the VRAM budget
# and meets the accuracy floor, or `None`. Then try a few budgets.

# %%
def choose(sel: pd.DataFrame, max_vram: float, min_accuracy: float):
    ### BEGIN SOLUTION
    ok = sel[(sel.VRAM_GB.fillna(0) <= max_vram) & (sel.accuracy >= min_accuracy)]
    return None if ok.empty else ok.sort_values("s_per_case").iloc[0].model
    ### END SOLUTION


for budget in (3, 6, 10):
    print(f"VRAM ≤ {budget} GB, accuracy ≥ 0.75 ->", choose(sel, budget, 0.75))

# %% [markdown]
# ## 🔍 Investigate
# 1. Which model would you propose for (a) a high-volume first-pass classifier, (b) the investigating agent? Why?
# 2. Using Part 4, estimate tokens/s for your chosen agent model on one DGX Spark. Is it fast enough for 500 tickets/day?
# 3. Which licence constraints would your legal team ask about?
