# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 2.2 — Fine-tuning lab: QLoRA with Unsloth, evaluation, versioned serving
#
# We train a **1.5B** model (Qwen2.5-1.5B-Instruct, 4-bit) on the cleaned SOC triage data from lab 2.1, compare it
# with the base model and with the large model, then serve it through Ollama with a version and a rollback path.
#
# ```
# prepared/train.jsonl ─► QLoRA (Unsloth, ~6 GB VRAM) ─► adapter v1.0.0 ─► eval vs base vs large ─► GGUF ─► Ollama soc-triage:v1.0.0
#                                                                     └─► model card + registry entry (model risk management)
# ```
# **Requirements:** Linux or WSL2, NVIDIA GPU ≥ 8 GB, `pip install -r requirements-finetune.txt`.
# Without them the notebook still runs the evaluation/serving parts with a *prompt-only stand-in* so Day 2 continues.

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, time, hashlib, inspect, shutil, subprocess, os
import numpy as np, pandas as pd
import plotly.express as px
from labkit import CFG, LLM, DATA, ROOT as LAB_ROOT
from labkit.config import hf_path

llm = LLM(app="lab-2.2")
PREP = LAB_ROOT / "data" / "finetune" / "prepared"
load = lambda f: [json.loads(x) for x in (PREP / f).read_text().splitlines() if x.strip()]
train, val, test = load("train.jsonl"), load("val.jsonl"), load("test.jsonl")
card_data = json.loads((PREP / "DATASET_CARD.json").read_text())
print(len(train), len(val), len(test), "| dataset sha256:", card_data["files_sha256"]["train"][:16])

VERSION = "1.0.0"
ADAPTER_DIR = LAB_ROOT / "models" / "adapters" / "soc-triage" / VERSION
OLLAMA_NAME = f"soc-triage:v{VERSION}"

try:
    import torch
    GPU = torch.cuda.is_available()
except ImportError:
    GPU = False
try:
    if GPU:
        from unsloth import FastLanguageModel
        UNSLOTH = True
    else:
        UNSLOTH = False
except Exception as e:
    print("Unsloth not available:", type(e).__name__, str(e)[:120])
    UNSLOTH = False
print("GPU:", GPU, "| Unsloth:", UNSLOTH)

# %% [markdown]
# ## 1. Free the GPU
# Ollama keeps models in VRAM for 30 minutes. Training needs that memory, so unload everything first.

# %%
print("unloaded:", llm.unload())
if GPU:
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory free: {free / 1e9:.1f} / {total / 1e9:.1f} GB")

# %% [markdown]
# ## 2. Load the 4-bit base model and attach LoRA adapters
# * `load_in_4bit=True` → QLoRA: frozen base weights in NF4 (≈1 GB for 1.5B parameters)
# * LoRA rank `r=16` on all attention and MLP projections (≈18M trainable parameters, 1.2%)
# * gradient checkpointing trades compute for memory

# %%
MAX_LEN = 512
if UNSLOTH:
    model, tokenizer = FastLanguageModel.from_pretrained(model_name=hf_path("finetune_base"), max_seq_length=MAX_LEN, load_in_4bit=True, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable / 1e6:.1f} M | GPU memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# %% [markdown]
# ## 3. Data → chat template
# The tokenizer's chat template turns `messages` into the exact text the model is trained on. We train only on the
# **assistant** part (the JSON decision), not on the prompt — the model should learn to answer, not to copy questions.

# %%
if UNSLOTH:
    from datasets import Dataset
    to_text = lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)}
    ds_train = Dataset.from_list([{"messages": r["messages"]} for r in train]).map(to_text)
    ds_val = Dataset.from_list([{"messages": r["messages"]} for r in val]).map(to_text)
    print(ds_train[0]["text"])

# %% [markdown]
# ## 4. Train
# Hyper-parameters for a small, clean dataset: 2 epochs, lr 2e-4, effective batch 16. Library versions differ in
# argument names, so we adapt to what is installed (a real-world habit: pin versions in production!).

# %%
EPOCHS = 2
if UNSLOTH:
    from trl import SFTTrainer, SFTConfig
    from unsloth.chat_templates import train_on_responses_only
    cfg = dict(dataset_text_field="text", per_device_train_batch_size=4, gradient_accumulation_steps=4, num_train_epochs=EPOCHS,
               learning_rate=2e-4, warmup_ratio=0.05, logging_steps=5, optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear",
               seed=3407, output_dir=str(LAB_ROOT / "models" / "checkpoints"), report_to="none", eval_steps=20, save_strategy="no")
    params = inspect.signature(SFTConfig).parameters
    cfg["max_length" if "max_length" in params else "max_seq_length"] = MAX_LEN
    cfg["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "steps"
    tparams = inspect.signature(SFTTrainer).parameters
    tok_kw = {"processing_class": tokenizer} if "processing_class" in tparams else {"tokenizer": tokenizer}
    trainer = SFTTrainer(model=model, train_dataset=ds_train, eval_dataset=ds_val, args=SFTConfig(**cfg), **tok_kw)
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
    t0 = time.time()
    stats = trainer.train()
    train_minutes = (time.time() - t0) / 60
    print(f"trained in {train_minutes:.1f} min | peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

# %%
if UNSLOTH:
    hist = pd.DataFrame(trainer.state.log_history)
    loss = pd.concat([hist[["step", "loss"]].dropna().assign(split="train").rename(columns={"loss": "value"}),
                      hist[["step", "eval_loss"]].dropna().assign(split="validation").rename(columns={"eval_loss": "value"})])
    display(px.line(loss, x="step", y="value", color="split", markers=True, title="Loss curves (validation going up = over-fitting)"))

# %% [markdown]
# ## 5. Evaluate: base vs fine-tuned vs large model
# Same 106 held-out examples, greedy decoding. Metrics: verdict accuracy, action accuracy, **valid JSON rate**, latency.

# %%
N_TEST = len(test)


def parse(txt):
    try:
        s = txt[txt.index("{"): txt.rindex("}") + 1]
        return json.loads(s)
    except Exception:
        return None


def score_rows(preds, name):
    rows = []
    for r, (p, dt) in zip(test[:N_TEST], preds):
        gold = json.loads(r["messages"][2]["content"])
        rows.append({"model": name, "scenario": r["scenario"], "valid_json": p is not None,
                     "verdict_ok": bool(p and p.get("verdict") == gold["verdict"]),
                     "action_ok": bool(p and p.get("next_action") == gold["next_action"]), "latency_s": dt})
    return rows


def hf_generate(messages, use_adapter=True):
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
    t0 = time.time()
    if use_adapter:
        out = model.generate(input_ids=ids, max_new_tokens=160, do_sample=False)
    else:
        with model.disable_adapter():
            out = model.generate(input_ids=ids, max_new_tokens=160, do_sample=False)
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True), time.time() - t0


results = []
if UNSLOTH:
    FastLanguageModel.for_inference(model)
    for name, use in (("base 1.5B (no adapter)", False), ("fine-tuned 1.5B", True)):
        preds = []
        for r in test[:N_TEST]:
            txt, dt = hf_generate(r["messages"][:2], use)
            preds.append((parse(txt), dt))
        results += score_rows(preds, name)
    print("example output:", hf_generate(test[0]["messages"][:2])[0])

# %% [markdown]
# The large model, prompted with the *long* policy prompt (it was not trained on our data):

# %%
SYSTEM_LONG = ("You are a bank SOC analyst. Decide true_positive or false_positive and the next action. Benign patterns: corporate VPN egress "
               "198.51.100.0/25 (Frankfurt); SCCM maintenance (svc_sccm, ccmexec.exe, Tuesday window); nightly svc_backup to the approved S3 "
               "bucket (DSP-07); allow-listed partner domains with SPF/DMARC pass; privileged changes with an approved change request; few "
               "failed logons after a password change. Actions: escalate_ir, contain_host, reset_credentials, close_benign, close_with_tuning. "
               "Return JSON with verdict, confidence, mitre, next_action, rationale.")
N_LARGE = min(N_TEST, 60)
preds = []
for r in test[:N_LARGE]:
    t0 = time.time()
    out = llm.chat([{"role": "system", "content": SYSTEM_LONG}, r["messages"][1]], model=CFG.model("main"), format="json", options={"temperature": 0})
    preds.append((parse(out["message"]["content"]), time.time() - t0))
results += score_rows(preds, f"large {CFG.model('main')} (prompted)")[:N_LARGE]
res = pd.DataFrame(results)
summary = res.groupby("model").agg(verdict_acc=("verdict_ok", "mean"), action_acc=("action_ok", "mean"), valid_json=("valid_json", "mean"),
                                   latency_s=("latency_s", "mean"), n=("verdict_ok", "size")).round(3)
summary

# %%
px.bar(summary.reset_index().melt(id_vars="model", value_vars=["verdict_acc", "action_acc", "valid_json"]), x="variable", y="value",
       color="model", barmode="group", title="Held-out test set: small fine-tuned model vs base vs large prompted model")

# %%
if len(res.model.unique()) > 1:
    display(px.bar(res.groupby(["model", "scenario"]).verdict_ok.mean().reset_index(), x="scenario", y="verdict_ok", color="model",
                   barmode="group", title="Verdict accuracy per scenario"))

# %% [markdown]
# ## 6. Save the adapter with a model card (model risk management)
# Policy MRM-AI-02 (knowledge base) requires: owner, version, base model + licence, **training-data lineage (hash)**,
# evaluation results, intended use, limitations, approval status. The adapter is tiny (tens of MB) and versioned.
#
# ### ✍️ Exercise 1 — complete the model card
# Fill in `intended_use`, `out_of_scope`, `limitations` and `monitoring` in a way a model validator would accept.

# %%
ft_metrics = summary.to_dict(orient="index")
model_card = {
    "name": "soc-triage", "version": VERSION, "owner": "SOC Engineering", "base_model": CFG.hf_models["finetune_base"],
    "base_license": "Apache-2.0 (Qwen2.5-1.5B-Instruct)", "method": "QLoRA r=16 alpha=16, all linear projections, 4-bit NF4 base",
    "training": {"epochs": EPOCHS, "lr": 2e-4, "effective_batch": 16, "max_len": MAX_LEN,
                 "minutes": round(train_minutes, 1) if UNSLOTH else None, "hardware": torch.cuda.get_device_name(0) if GPU else "n/a"},
    "data": {"dataset": card_data["dataset"], "dataset_version": card_data["version"], "train_sha256": card_data["files_sha256"]["train"],
             "pii_remaining": card_data["pii"]["remaining_after_redaction"]},
    "evaluation": ft_metrics, "status": "candidate - pending independent validation", "approved_by": None,
    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
}
### BEGIN SOLUTION
model_card.update({
    "intended_use": "First-pass triage decision (verdict, next action) for the six SIEM rules AUTH-007, AUTH-012, MAIL-003, EDR-021, NET-030, IAM-004, "
                    "given an evidence summary produced by the investigating agent. Output is a recommendation reviewed by the agent team / an analyst.",
    "out_of_scope": "Other detection rules; raw logs as input; autonomous closing of tickets; any customer-facing use.",
    "limitations": "Trained on synthetic data from one bank's playbooks; does not know new benign patterns until retrained; "
                   "inherits errors of the evidence summary; may be overconfident (confidence is not calibrated).",
    "monitoring": "Weekly accuracy on analyst-reviewed tickets; drift threshold 5 percentage points triggers re-validation (MRM-AI-02); "
                  "rollback to previous approved version within 1 hour via the Ollama alias soc-triage:prod.",
})
### END SOLUTION
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
if UNSLOTH:
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    files = sorted(ADAPTER_DIR.glob("*.safetensors"))
    model_card["adapter_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
(ADAPTER_DIR / "MODEL_CARD.json").write_text(json.dumps(model_card, indent=2, default=str))
REG = LAB_ROOT / "models" / "registry.json"
registry = json.loads(REG.read_text()) if REG.exists() else []
registry = [e for e in registry if e["version"] != VERSION] + [{"name": "soc-triage", "version": VERSION, "path": str(ADAPTER_DIR.relative_to(LAB_ROOT)),
                                                              "status": model_card["status"], "ollama": OLLAMA_NAME}]
REG.write_text(json.dumps(registry, indent=2))
print(json.dumps(model_card, indent=1, default=str)[:1500])

# %% [markdown]
# ## 7. Serve it with Ollama
# Ollama serves GGUF files. Unsloth merges the adapter into the base and writes a quantised GGUF; we then register it
# with an explicit chat template, a **version tag** and an alias.
#
# If GGUF export is not possible (e.g. no internet to build llama.cpp in an air-gapped lab), the fallback creates a
# **prompt-only stand-in** from the small base model so the following labs still run — clearly labelled as *not* fine-tuned.

# %%
TEMPLATE = ('{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n')
SYSTEM_SHORT = card_data["system_prompt"]
served = None
if UNSLOTH:
    try:
        gguf_dir = LAB_ROOT / "models" / "gguf" / f"soc-triage-{VERSION}"
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method="q4_k_m")
        gguf = sorted(list(gguf_dir.rglob("*.gguf")) + list(pathlib.Path(str(gguf_dir) + "_gguf").rglob("*.gguf")), key=lambda p: p.stat().st_size)[0]
        modelfile = gguf_dir / "Modelfile"
        modelfile.write_text(f'FROM {gguf.resolve()}\nTEMPLATE """{TEMPLATE}"""\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n'
                             f'SYSTEM "{SYSTEM_SHORT}"\n')
        subprocess.run(["ollama", "create", OLLAMA_NAME, "-f", str(modelfile)], check=True)
        served = "fine-tuned GGUF"
    except Exception as e:
        print("GGUF export / ollama create failed:", type(e).__name__, str(e)[:300])
if served is None:
    stand_in = llm.http.post(llm.base + "/api/create", json={"model": OLLAMA_NAME, "from": CFG.model("small"), "system": SYSTEM_LONG,
                                                          "parameters": {"temperature": 0}, "stream": False})
    print("created prompt-only stand-in:", stand_in.status_code, stand_in.text[:200])
    served = "prompt-only stand-in (NOT fine-tuned)"
# aliases: v1 = latest 1.x, prod = what production uses (moved only after approval)
for alias in ("soc-triage:v1", "soc-triage:prod"):
    llm.http.post(llm.base + "/api/copy", json={"source": OLLAMA_NAME, "destination": alias})
print("serving:", served)

# %% [markdown]
# Test the served model through the gateway — this is how the agent team (lab 2.6) will call it:

# %%
r = llm.chat([{"role": "user", "content": test[0]["messages"][1]["content"]}], model="soc-triage:v1", format="json", options={"temperature": 0})
print(r["message"]["content"], f"\n{r['latency_s']:.2f}s  {r.get('eval_count')} tokens")
preds = []
for ex in test[:40]:
    t0 = time.time()
    out = llm.chat([{"role": "user", "content": ex["messages"][1]["content"]}], model="soc-triage:v1", format="json", options={"temperature": 0})
    preds.append((parse(out["message"]["content"]), time.time() - t0))
served_rows = pd.DataFrame(score_rows(preds, f"soc-triage:v1 via Ollama ({served})"))
served_rows[["verdict_ok", "action_ok", "valid_json", "latency_s"]].mean().round(3)

# %% [markdown]
# ### Rollback drill
# Production points at the alias `soc-triage:prod`. Rolling back = re-pointing the alias to the previous approved
# version (MRM-AI-02: within one hour). Here we simulate a bad v1.0.1 and roll back.

# %%
llm.http.post(llm.base + "/api/copy", json={"source": OLLAMA_NAME, "destination": "soc-triage:v1.0.1"})   # pretend new version
llm.http.post(llm.base + "/api/copy", json={"source": "soc-triage:v1.0.1", "destination": "soc-triage:prod"})
print("prod -> v1.0.1 ... monitoring detects a regression ... rolling back")
llm.http.post(llm.base + "/api/copy", json={"source": OLLAMA_NAME, "destination": "soc-triage:prod"})
digest = {m["name"]: m["digest"][:12] for m in llm.tags() if m["name"].startswith("soc-triage")}
digest

# %% [markdown]
# ### Alternative: serve the adapter with vLLM (Linux, production style)
# vLLM can load the base model once and hot-swap LoRA adapters per request — ideal when you have several fine-tunes:
# ```bash
# vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-lora --max-lora-rank 16 \
#      --lora-modules soc-triage-1.0.0=models/adapters/soc-triage/1.0.0
# # then call model="soc-triage-1.0.0" on the OpenAI-compatible endpoint
# ```
#
# ## 🔍 Investigate
# 1. Where did fine-tuning help most (which scenarios)? Where not — and is that a data problem?
# 2. Compare latency and tokens: what does the fine-tuned small model save per 1,000 tickets?
# 3. What would trigger version 1.1.0 vs 2.0.0 of this adapter?
# 4. Which artefacts must the Model Validation team receive to approve `status`?
