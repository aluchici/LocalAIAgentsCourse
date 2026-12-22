# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 2.1 — When to prompt, retrieve or fine-tune — and preparing clean training data
#
# | Need | Best tool |
# |---|---|
# | knowledge that changes (policies, playbooks, IOCs) | **RAG** — update the index, not the model |
# | a new *behaviour*: output format, style, domain judgement, shorter prompts | **fine-tuning** |
# | a quick experiment, few examples, behaviour mostly there | **prompting** (+ few-shot) |
# | speed/cost: do a narrow task with a *small* model | **fine-tuning (distillation)** |
#
# Our case: the SOC triage *decision* (evidence → verdict/action JSON) is a narrow, repetitive judgement.
# A small model is 3–5× faster but less accurate. Can fine-tuning close the gap? First: the data.
#
# The raw file `data/generated/finetune/raw_examples.jsonl` is deliberately dirty — like real exports from a
# ticketing system: duplicates, empty rows, **customer PII in analyst notes**, and a few **wrong labels**.

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, time, hashlib, re
from collections import Counter
import numpy as np, pandas as pd
import plotly.express as px
from pydantic import BaseModel, Field
from labkit import CFG, LLM, DATA, ROOT as LAB_ROOT
from labkit import pii
from labkit.soc import format_triage_input

llm = LLM(app="lab-2.1")
raw = [json.loads(x) for x in (DATA / "finetune" / "raw_examples.jsonl").read_text().splitlines()]
HIDDEN = json.loads((DATA / "finetune" / "_hidden_truth.json").read_text())   # only for *evaluating* our cleaning
df = pd.json_normalize(raw)
print(len(df), "raw examples")
df.head(3)

# %% [markdown]
# ## 1. Why fine-tune? Small vs large model on this task (few-shot prompt)

# %%
SYSTEM_LONG = ("You are a bank SOC analyst. Decide if the alert is true_positive (malicious, needs response) or false_positive. "
               "Known benign patterns: corporate VPN egress 198.51.100.0/25 (Frankfurt), SCCM maintenance (svc_sccm, ccmexec.exe, Tuesday window), "
               "nightly svc_backup transfers to the approved S3 bucket (DSP-07), allow-listed partner domains with SPF/DMARC pass, "
               "privileged changes covered by an approved change request, few failed logons right after a password change. "
               "Actions: escalate_ir, contain_host, reset_credentials, close_benign, close_with_tuning.")


from typing import Literal


class Decision(BaseModel):
    verdict: Literal["true_positive", "false_positive"]
    confidence: float
    mitre: str
    next_action: str
    rationale: str


clean_pool = [r for r in raw if r.get("evidence") and not HIDDEN.get(r["id"], {}).get("noisy_label") and "duplicate_of" not in HIDDEN.get(r["id"], {})]
rng = np.random.default_rng(1)
probe = [clean_pool[i] for i in rng.choice(len(clean_pool), 30, replace=False)]


def run_model(model, examples, system=SYSTEM_LONG):
    ok = act = 0
    t0 = time.time()
    for ex in examples:
        prompt = format_triage_input(ex["ticket"], ex["evidence"])
        try:
            d = llm.json(prompt, Decision, system=system, model=model, options={"temperature": 0})
            ok += d.verdict == ex["label"]["verdict"]
            act += d.next_action == ex["label"]["next_action"]
        except Exception:
            pass
    n = len(examples)
    return {"model": model, "verdict_acc": ok / n, "action_acc": act / n, "s_per_case": (time.time() - t0) / n}


base_cmp = pd.DataFrame([run_model(CFG.model("small"), probe), run_model(CFG.model("main"), probe)])
base_cmp

# %% [markdown]
# ## 2. Data quality: broken rows and duplicates

# %%
empty = df[(df.ticket.str.strip() == "") | (df.evidence.apply(len) == 0)]
print("empty/broken rows:", len(empty))
dist = df[df.scenario != "unknown"].groupby(["scenario", "label.verdict"]).size().reset_index(name="n")
px.bar(dist, x="scenario", y="n", color="label.verdict", title="Label distribution by scenario (is it balanced?)")

# %% [markdown]
# ### ✍️ Exercise 1 — deduplicate
# Exact duplicates are easy; *near* duplicates (extra whitespace, different case) are not. Write `dedupe_key(row)`
# that normalises ticket + evidence (lowercase, collapse whitespace, sort evidence lines) and returns a hash.

# %%
def dedupe_key(row) -> str:
    ### BEGIN SOLUTION
    norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
    payload = norm(row["ticket"]) + "||" + "|".join(sorted(norm(e) for e in row["evidence"]))
    return hashlib.sha256(payload.encode()).hexdigest()
    ### END SOLUTION


rows = [r for r in raw if r.get("evidence") and r.get("ticket", "").strip()]
seen, dedup, dups = set(), [], []
for r in rows:
    k = dedupe_key(r)
    (dups if k in seen else dedup).append(r)
    seen.add(k)
kept_ids = {r["id"] for r in dedup}
pairs = [(i, v["duplicate_of"]) for i, v in HIDDEN.items() if "duplicate_of" in v]
collapsed = sum(1 for a, b in pairs if not (a in kept_ids and b in kept_ids))
print(f"removed {len(dups)} rows; planted duplicate pairs collapsed: {collapsed}/{len(pairs)} "
      f"(the rest of the removals are natural duplicates: identical evidence generated twice)")

# %% [markdown]
# ## 3. Personal data must not end up in model weights
# A fine-tuned model can **memorise and regurgitate** training text. Customer names, IBANs, CNPs and card numbers in
# analyst notes would become extractable from the model — and the model would become personal data under GDPR.

# %%
found = Counter()
examples = []
for r in dedup:
    text = r["analyst_note"] + " " + " ".join(r["evidence"])
    for h in pii.find_pii(text):
        found[h["type"]] += 1
        if len(examples) < 8:
            examples.append({"id": r["id"], "type": h["type"], "value": h["value"], "checksum_valid": h["valid"]})
display(px.bar(x=list(found), y=list(found.values()), labels={"x": "PII type", "y": "occurrences"}, title="PII found in the raw training data"))
pd.DataFrame(examples)

# %% [markdown]
# Note `checksum_valid=False`: our synthetic IBANs/cards fail their checksums. If you redact *only* checksum-valid
# numbers you miss them — for training data, **recall beats precision**: redact anything that looks like PII.
#
# ### ✍️ Exercise 2 — clean every record
# Write `clean(r)`: redact PII in the analyst note **and** in evidence lines (style `"tag"`), drop notes that are empty after
# redaction, and return the cleaned record. Then verify that no PII remains anywhere.

# %%
def clean(r: dict) -> dict:
    ### BEGIN SOLUTION
    note, _ = pii.redact(r["analyst_note"])
    ev = [pii.redact(e)[0] for e in r["evidence"]]
    note = "" if re.fullmatch(r"\s*(Analyst note:)?\s*", note) else note
    return {**r, "analyst_note": note, "evidence": ev}
    ### END SOLUTION


cleaned = [clean(r) for r in dedup]
left = sum(len(pii.find_pii(r["analyst_note"] + " " + " ".join(r["evidence"]))) for r in cleaned)
print("PII remaining after cleaning:", left)
print("example:", cleaned[[i for i, r in enumerate(dedup) if r["analyst_note"]][0]]["analyst_note"])

# %% [markdown]
# ## 4. Label quality
# ~4% of labels are wrong (on purpose). Two complementary checks:
# 1. a cheap **rule-based linter** over the whole dataset (keywords that contradict the label),
# 2. an expensive **teacher model** (larger LLM) that re-labels a sample — this is also **distillation**: the
#    teacher's judgement and rationales become training targets for the small student model.

# %%
FP_HINTS = ["corporate vpn egress", "allow-listed partner", "ccmexec", "destination on dsp-07", "approved change", "own workstation",
            "known-good", "jump host", "maintenance window", "recurring nightly", "password change"]
TP_HINTS = ["not in corporate vpn", "no change request", "malicious", "beaconing", "not on dsp-07", "forwarding to external", "spawned",
            "iex downloadstring", "c2", "rundll32", "unusual host", "python-requests", "not sanctioned"]


def lint(r):
    text = " ".join(r["evidence"]).lower()
    fp = sum(h in text for h in FP_HINTS)
    tp = sum(h in text for h in TP_HINTS)
    expected = "true_positive" if tp > fp else "false_positive" if fp > tp else None
    return expected is not None and expected != r["label"]["verdict"]


flagged = [r for r in cleaned if lint(r)]
noisy = {i for i, v in HIDDEN.items() if v.get("noisy_label")}
hit = {r["id"] for r in flagged} & noisy
present_noisy = noisy & {r["id"] for r in cleaned}
print(f"linter flagged {len(flagged)}; really noisy among them: {len(hit)}  (precision {len(hit) / max(1, len(flagged)):.2f}, "
      f"recall {len(hit) / max(1, len(present_noisy)):.2f})")

# %% [markdown]
# Now the teacher. It relabels every linter-flagged example plus a random sample (to estimate what the linter misses).

# %%
TEACH_N = 40
sample_ids = {r["id"] for r in flagged} | {cleaned[i]["id"] for i in rng.choice(len(cleaned), TEACH_N, replace=False)}
to_teach = [r for r in cleaned if r["id"] in sample_ids]
teacher_rows = []
t0 = time.time()
for r in to_teach:
    try:
        d = llm.json(format_triage_input(r["ticket"], r["evidence"]), Decision, system=SYSTEM_LONG, model=CFG.model("teacher"),
                     options={"temperature": 0})
        teacher_rows.append({"id": r["id"], "label": r["label"]["verdict"], "teacher": d.verdict, "teacher_rationale": d.rationale,
                             "flagged_by_linter": r["id"] in {f["id"] for f in flagged}, "really_noisy": r["id"] in noisy})
    except Exception as e:
        print("teacher failed on", r["id"], e)
tdf = pd.DataFrame(teacher_rows)
print(f"teacher labelled {len(tdf)} examples in {time.time() - t0:.0f}s")
tdf["disagree"] = tdf.label != tdf.teacher
pd.crosstab(tdf.disagree, tdf.really_noisy, rownames=["teacher disagrees"], colnames=["label really wrong"])

# %% [markdown]
# **Policy:** drop examples where the linter *and* the teacher both disagree with the label (high confidence the label
# is wrong); send single disagreements to a human reviewer. Keep the teacher's rationales where it agrees (distillation).

# %%
drop = set(tdf[(tdf.disagree) & (tdf.flagged_by_linter)].id)
review = set(tdf[(tdf.disagree) & (~tdf.flagged_by_linter)].id)
rationale = dict(zip(tdf[~tdf.disagree].id, tdf[~tdf.disagree].teacher_rationale))
final = []
for r in cleaned:
    if r["id"] in drop:
        continue
    lab = dict(r["label"])
    if r["id"] in rationale and rationale[r["id"]]:
        lab["rationale"] = rationale[r["id"]][:300]
    final.append({**r, "label": lab})
print(f"kept {len(final)} | dropped as mislabelled {len(drop)} | to human review {len(review)} | distilled rationales {len(rationale)}")
print("noisy labels still in the final set:", len({r['id'] for r in final} & noisy))

# %% [markdown]
# ## 5. Format as chat examples and split
# Fine-tuned models need **short** prompts: the policy knowledge moves into the weights. Compare the token cost of
# the system prompt the student will use vs the long one above.

# %%
SYSTEM_SHORT = "You are the Danubia Bank SOC triage model. Return the triage decision as JSON."


def to_chat(r):
    target = {k: r["label"][k] for k in ("verdict", "confidence", "mitre", "next_action", "rationale")}
    return {"id": r["id"], "scenario": r["scenario"], "messages": [
        {"role": "system", "content": SYSTEM_SHORT},
        {"role": "user", "content": format_triage_input(r["ticket"], r["evidence"], r["analyst_note"])},
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]}


records = [to_chat(r) for r in final]
# stratified split 80/10/10 by scenario+verdict
records.sort(key=lambda x: x["id"])
groups = {}
for rec in records:
    groups.setdefault(rec["scenario"] + json.loads(rec["messages"][2]["content"])["verdict"], []).append(rec)
split = {"train": [], "val": [], "test": []}
for g in groups.values():
    n = len(g)
    split["test"] += g[: n // 10]
    split["val"] += g[n // 10: n // 5]
    split["train"] += g[n // 5:]
OUT = DATA.parent / "finetune" / "prepared"
OUT.mkdir(parents=True, exist_ok=True)
hashes = {}
for k, v in split.items():
    p = OUT / f"{k}.jsonl"
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in v) + "\n", encoding="utf-8")
    hashes[k] = hashlib.sha256(p.read_bytes()).hexdigest()
print({k: len(v) for k, v in split.items()}, "->", OUT)

# %% [markdown]
# Token lengths decide `max_seq_length` for training (longer = more GPU memory):

# %%
try:
    from transformers import AutoTokenizer
    from labkit.config import hf_path
    ttok = AutoTokenizer.from_pretrained(hf_path("finetune_base"))
    lengths = [len(ttok.apply_chat_template(r["messages"], tokenize=True)) for r in split["train"]]
    how = "tokenizer"
except Exception:
    lengths = [sum(len(m["content"]) for m in r["messages"]) // 4 + 20 for r in split["train"]]
    how = "≈ chars/4"
print(f"p50={np.percentile(lengths, 50):.0f}  p99={np.percentile(lengths, 99):.0f}  max={max(lengths)} tokens ({how})")
px.histogram(x=lengths, nbins=40, title="Training example length (tokens) → max_seq_length 512 is plenty").update_xaxes(title="tokens")

# %% [markdown]
# ### The dataset card (model risk management)
# Policy MRM-AI-02 requires training-data lineage. Record what went in, what was removed and why, with hashes.

# %%
card = {"dataset": "soc-triage-sft", "version": "1.0.0", "created": time.strftime("%Y-%m-%d"), "source": "data/generated/finetune/raw_examples.jsonl (synthetic)",
        "source_sha256": hashlib.sha256((DATA / "finetune" / "raw_examples.jsonl").read_bytes()).hexdigest(),
        "counts": {"raw": len(raw), "broken": len(empty), "duplicates_removed": len(dups), "mislabelled_removed": len(drop),
                   "sent_to_human_review": len(review), **{k: len(v) for k, v in split.items()}},
        "pii": {"found": dict(found), "remaining_after_redaction": left, "method": "labkit.pii regex + tag redaction (no checksum filter)"},
        "labels": {"linter": "keyword contradiction rules", "teacher_model": CFG.model("teacher"), "teacher_sample": len(tdf),
                   "distilled_rationales": len(rationale)},
        "files_sha256": hashes, "system_prompt": SYSTEM_SHORT}
(OUT / "DATASET_CARD.json").write_text(json.dumps(card, indent=2))
print(json.dumps(card, indent=2)[:1200])

# %% [markdown]
# ## 6. LoRA and QLoRA — why this fits on an 8–12 GB card
# LoRA freezes the base weights `W` and learns a low-rank update `ΔW = B·A` (rank *r*) for selected matrices.
# Trainable parameters per matrix: `r × (d_in + d_out)` instead of `d_in × d_out`.
# QLoRA additionally stores the frozen base in **4-bit** (NF4).

# %%
# Qwen2.5-1.5B-Instruct shapes
H, I, L, KV = 1536, 8960, 28, 256
mats = {"q_proj": (H, H), "k_proj": (H, KV), "v_proj": (H, KV), "o_proj": (H, H), "gate_proj": (H, I), "up_proj": (H, I), "down_proj": (I, H)}
TOTAL = 1.54e9
rows = [{"r": r, "trainable_M": L * sum(r * (a + b) for a, b in mats.values()) / 1e6} for r in (4, 8, 16, 32, 64)]
lora = pd.DataFrame(rows)
lora["% of model"] = (lora.trainable_M * 1e6 / TOTAL * 100).round(2)
display(lora)
mem = pd.DataFrame([
    {"method": "full fine-tune (bf16 + AdamW)", "GB": TOTAL * (2 + 2 + 8 + 4) / 1e9 + 2},
    {"method": "LoRA r=16 (bf16 base)", "GB": TOTAL * 2 / 1e9 + 18.5e6 * 16 / 1e9 + 2},
    {"method": "QLoRA r=16 (4-bit base)", "GB": TOTAL * 0.55 / 1e9 + 18.5e6 * 16 / 1e9 + 1.5},
])
fig = px.bar(mem, x="method", y="GB", text_auto=".1f", title="Approx. training memory for a 1.5B model (batch 4 × 512 tokens)")
fig.add_hline(y=8, line_dash="dash", annotation_text="8 GB")
fig.add_hline(y=12, line_dash="dash", annotation_text="12 GB")
fig

# %% [markdown]
# ## 🔍 Investigate
# 1. Which removal step mattered most for *safety*? Which for *quality*?
# 2. The teacher is also wrong sometimes. How would you estimate the teacher's own error rate?
# 3. Distillation from a model you are not licensed to use for training can breach its licence — check the teacher's terms.
# 4. What goes into the model inventory entry for this dataset (see policy POL-AI-002 in the knowledge base)?
