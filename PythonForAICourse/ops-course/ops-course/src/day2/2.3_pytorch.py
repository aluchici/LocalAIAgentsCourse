# %% [markdown]
# # 2.3 Deep learning with PyTorch
#
# **Day 2 · 45 min** — demo 10 · guided 18 · independent 10 · wrap-up 3 (+ buffer)
#
# **You will:** see what "training a neural network" really means — tensors, automatic gradients
# and gradient descent — train a small network on the host-risk data and compare it with 2.2,
# then use a **pretrained embedding model** to search the runbooks by meaning.
#
# **Running project:** `search_runbooks()` becomes the agent's knowledge tool in 2.5 (RAG), and the
# embedding idea is what makes LLMs work at all.
#
# > Exercises marked ⭐ are stretch goals for faster participants. A green ✅ means your answer passed.

# %%
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from labkit import DATA_DIR, check

torch.set_num_threads(2)          # a shared lab machine: don't grab every core
torch.manual_seed(42)             # reproducible "random" weights
print("torch", torch.__version__, "· threads", torch.get_num_threads(), "· GPU:", torch.cuda.is_available())

# %% [markdown]
# ## 1. Demo: tensors are NumPy arrays that can learn (instructor, 4 min)
#
# A **tensor** is an n-dimensional array, like NumPy's, with two extras: it can run on a GPU, and
# it can remember how it was computed so PyTorch can work out **gradients** automatically.
# Deep learning uses `float32` (half the memory of NumPy's default `float64`, plenty precise).

# %%
util_np = np.array([[41.0, 55.5, 78.2], [12.0, 33.3, 97.1]])      # 2 links x 3 samples
util = torch.from_numpy(util_np).float()                            # float64 -> float32
print(util, util.shape, util.dtype)

print("mean per link :", util.mean(dim=1))                          # dim=1: across columns
print("busy mask     :", util > 80)
print("as fraction   :", util / 100)
w = torch.tensor([[0.5], [0.3], [0.2]])                             # 3 x 1
print("weighted (matrix multiply, 2x3 @ 3x1):", (util @ w).squeeze())
print("back to NumPy :", util.numpy().round(1).tolist())

# %% [markdown]
# ## 2. Demo: autograd — PyTorch computes slopes for you (instructor, 3 min)
#
# For `y = (3w - 6)²` the slope (derivative) at `w = 1` is `2·(3w - 6)·3 = -18`: increasing `w`
# makes `y` smaller. `requires_grad=True` asks PyTorch to track the maths; `backward()` fills `.grad`.

# %%
w = torch.tensor(1.0, requires_grad=True)
y = (3 * w - 6) ** 2
y.backward()                          # compute dy/dw
print("y =", y.item(), "· dy/dw =", w.grad.item())

# %% [markdown]
# **Gradient descent** = repeat: compute the error, ask for its slope, take a small step downhill.
# `lr` (learning rate) is the step size. That loop is all "training" ever is.

# %% [markdown]
# ### Exercise 1 — gradient descent by hand on the Branch 03 trend
#
# Fit `peak ≈ a·day + b` to the weekday daily peaks of `br03-rtr-01` (from 2.1/2.2), using only
# tensors and autograd. `day` is scaled to 0..1 so a single learning rate works for both numbers.
# In each of the 500 steps:
#
# 1. `pred = a * x + b`, `loss = ((pred - y) ** 2).mean()` (mean squared error);
# 2. `loss.backward()`;
# 3. inside `with torch.no_grad():` update `a -= lr * a.grad` and the same for `b`;
# 4. reset the gradients: `a.grad.zero_()`, `b.grad.zero_()` (PyTorch *adds* gradients up otherwise).

# %%
metrics = pd.read_csv(DATA_DIR / "metrics" / "interface_metrics.csv", parse_dates=["timestamp"])
s = metrics.loc[metrics["hostname"] == "br03-rtr-01"].set_index("timestamp")["in_util_pct"]
peak = s.resample("D").max()
peak = peak[peak.index.dayofweek < 5]                                # weekdays only
days = ((peak.index - peak.index[0]).days).to_numpy()

x = torch.tensor(days / 27, dtype=torch.float32)                     # 0..1
y = torch.tensor(peak.to_numpy(), dtype=torch.float32)
a = torch.zeros((), requires_grad=True)
b = torch.zeros((), requires_grad=True)
lr = 0.5
losses = []

for step in range(500):
    ### BEGIN SOLUTION
    pred = a * x + b
    loss = ((pred - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        a -= lr * a.grad
        b -= lr * b.grad
    a.grad.zero_()
    b.grad.zero_()
    ### END SOLUTION
    losses.append(loss.item())

slope_per_day = a.item() / 27
print(f"peak ≈ {slope_per_day:.2f}·day + {b.item():.1f}   (final MSE {losses[-1]:.1f})")
ref_slope, ref_b = np.polyfit(days, peak.to_numpy(), 1)
print(f"NumPy least squares: {ref_slope:.2f}·day + {ref_b:.1f}")

check(losses[-1] < losses[0] / 50, "loss went down a lot", hint="did you zero the gradients after each step?")
check(abs(slope_per_day - ref_slope) < 0.1 and abs(b.item() - ref_b) < 2, "same line as least squares")

# %% [markdown]
# ### Exercise 2 — the same with PyTorch building blocks
#
# Real code uses ready-made parts: `nn.Linear(1, 1)` holds `a` and `b` (called *weight* and *bias*),
# `nn.MSELoss()` is the loss, and an **optimizer** does the update + zeroing. The training loop
# below is the one you will see in every PyTorch project. Complete the four lines in the loop:
# `optimizer.zero_grad()`, compute `loss = loss_fn(model(X), Y)`, `loss.backward()`, `optimizer.step()`.

# %%
X = x.unsqueeze(1)                      # nn layers want (rows, features): shape (20, 1)
Y = y.unsqueeze(1)
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(500):
    ### BEGIN SOLUTION
    optimizer.zero_grad()
    loss = loss_fn(model(X), Y)
    loss.backward()
    optimizer.step()
    ### END SOLUTION

print(f"nn.Linear: {model.weight.item() / 27:.2f}·day + {model.bias.item():.1f}  (MSE {loss.item():.1f})")
check(abs(model.weight.item() / 27 - ref_slope) < 0.1, "nn.Linear learned the same slope",
      hint="zero_grad -> forward -> loss -> backward -> step")

# %% [markdown]
# ## 3. A small neural network for host risk (guided, 10 min)
#
# A **multi-layer perceptron (MLP)** stacks linear layers with a non-linearity (`ReLU` = "negative
# becomes 0") between them, so it can learn curved decision boundaries. We write it as a class
# that subclasses `nn.Module` — the same pattern as the classes of module 1.6.
#
# Networks need **standardised** inputs (mean 0, std 1); we compute mean/std on the training
# weeks only. The output is one number per host (a *logit*); `sigmoid` turns it into a probability.

# %%
from sklearn.metrics import average_precision_score, precision_score, recall_score

from ops_toolkit.features import NUMERIC_FEATURES, add_derived

hw = add_derived(pd.read_csv(DATA_DIR / "ml" / "host_weeks.csv"))
weeks = sorted(hw["week_start"].unique())
tr = hw[hw["week_start"].isin(weeks[:18])]                       # same split as 2.2
va = hw[hw["week_start"].isin(weeks[18:22])]
te = hw[hw["week_start"].isin(weeks[22:])]

mu, sd = tr[NUMERIC_FEATURES].mean(), tr[NUMERIC_FEATURES].std()


def to_tensor(df):
    return torch.tensor(((df[NUMERIC_FEATURES] - mu) / sd).to_numpy(), dtype=torch.float32)


X_tr, X_va, X_te = to_tensor(tr), to_tensor(va), to_tensor(te)
y_tr = torch.tensor(tr["incident_next_week"].to_numpy(), dtype=torch.float32)
y_va, y_te = va["incident_next_week"].to_numpy(), te["incident_next_week"].to_numpy()
print(X_tr.shape, X_va.shape, X_te.shape, "· positive rate", round(y_tr.mean().item(), 3))

# %% [markdown]
# ### Exercise 3 — define the network
#
# Complete `RiskNet`: in `__init__` create `self.layers = nn.Sequential(...)` with
# `Linear(n_features, 32) → ReLU → Linear(32, 16) → ReLU → Linear(16, 1)`; `forward(x)` returns
# `self.layers(x).squeeze(1)` (one logit per row).

# %%
class RiskNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        ### BEGIN SOLUTION
        self.layers = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1),
        )
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        return self.layers(x).squeeze(1)
        ### END SOLUTION


torch.manual_seed(42)
net = RiskNet(len(NUMERIC_FEATURES))
print(net)
n_params = sum(p.numel() for p in net.parameters())
print("trainable parameters:", n_params)
check(net(X_tr[:5]).shape == (5,), "one logit per host", hint="squeeze(1) removes the last dimension")
check(n_params == 12 * 32 + 32 + 32 * 16 + 16 + 16 + 1, "layer sizes 12 → 32 → 16 → 1")

# %% [markdown]
# ### Exercise 4 — train with mini-batches and a class weight
#
# `BCEWithLogitsLoss(pos_weight=...)` is the loss for yes/no problems; `pos_weight ≈ negatives /
# positives` (about 7) plays the role of `class_weight="balanced"` from 2.2. A `DataLoader` serves
# shuffled **mini-batches** of 64 rows (shuffling rows *within* the training weeks is fine; the split
# by week already protects the test). One **epoch** = one pass over the training data.
#
# Write the inner loop (same 4 lines as Exercise 2) and, after each epoch, record the validation
# PR-AUC in `history`. Use `net.eval()` + `torch.no_grad()` for validation, `net.train()` before training.

# %%
from torch.utils.data import DataLoader, TensorDataset

pos_weight = (1 - y_tr.mean()) / y_tr.mean()
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
history = []

for epoch in range(25):
    net.train()
    for xb, yb in loader:
        ### BEGIN SOLUTION
        optimizer.zero_grad()
        loss = loss_fn(net(xb), yb)
        loss.backward()
        optimizer.step()
        ### END SOLUTION
    net.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(net(X_va)).numpy()
    history.append(average_precision_score(y_va, p_va))

print("validation PR-AUC per epoch:", np.round(history, 3))
plt.figure(figsize=(6, 2.5))
plt.plot(range(1, len(history) + 1), history, marker="o")
plt.xlabel("epoch"); plt.ylabel("valid PR-AUC"); plt.title("RiskNet training")
plt.show()

check(len(history) == 25 and max(history) > 3 * y_va.mean(), "network learned something useful",
      hint="loss_fn(net(xb), yb) — the network outputs logits, the loss applies sigmoid itself")

# %% [markdown]
# ## 4. Independent exercise A (5 min) — is the neural network better than 2.2?
#
# Evaluate `net` on the **test weeks** with the same metrics and the same rule as 2.2: choose the
# threshold on validation as the lowest value in 0.30..0.95 that flags at most 20 hosts per week,
# then report PR-AUC, precision and recall on test. Load the 2.2 model from
# `MODELS_DIR / "host_risk.joblib"` (via `ops_toolkit.risk.load_model()`) and compute its test PR-AUC
# for comparison. Store the results in `comparison` (a DataFrame with a `pr_auc` column, one row per model).

# %%
from ops_toolkit.risk import load_model

artefact = load_model()                                  # the file you saved in 2.2
print("2.2 model trained by:", artefact["trained_by"], "· threshold", artefact["threshold"])

### BEGIN SOLUTION
net.eval()
with torch.no_grad():
    p_va = torch.sigmoid(net(X_va)).numpy()
    p_te = torch.sigmoid(net(X_te)).numpy()
n_va_weeks = va["week_start"].nunique()
thr = next(float(round(t, 2)) for t in np.arange(0.30, 0.96, 0.01) if (p_va >= t).sum() / n_va_weeks <= 20)
p_te_sk = artefact["model"].predict_proba(te[artefact["features"]])[:, 1]
comparison = pd.DataFrame({
    "pr_auc": [average_precision_score(y_te, p_te), average_precision_score(y_te, p_te_sk)],
    "precision": [precision_score(y_te, p_te >= thr), precision_score(y_te, p_te_sk >= artefact["threshold"])],
    "recall": [recall_score(y_te, p_te >= thr), recall_score(y_te, p_te_sk >= artefact["threshold"])],
}, index=["RiskNet (2.3)", f"sklearn ({artefact['trained_by']}, 2.2)"]).round(3)
### END SOLUTION

print(comparison)
check("pr_auc" in comparison and len(comparison) == 2, "two models compared")
check(comparison["pr_auc"].min() > 2.5 * y_te.mean(), "both well above the random baseline")
check(abs(comparison["pr_auc"].iloc[0] - comparison["pr_auc"].iloc[1]) < 0.15, "and close to each other")

# %% [markdown]
# On a small table of 12 hand-made features, a neural network rarely beats logistic regression —
# and it is harder to explain to an auditor. Deep learning wins on **raw, unstructured** data:
# text, images, long sequences. Which is exactly where we use it next.

# %% [markdown]
# ## 5. Demo: pretrained embedding models (instructor, 3 min)
#
# An **embedding model** is a neural network (trained by someone else on millions of sentences) that
# turns text into a vector of numbers, so that texts with similar **meaning** get similar vectors.
# We compare vectors with **cosine similarity**: 1 = same direction, 0 = unrelated.
#
# `labkit.get_embedder()` returns the lab's local model (`all-MiniLM-L6-v2`, 384 numbers per text,
# runs on CPU, no data leaves the machine). If the model is not installed it falls back to a
# keyword-level "hashing" embedder and prints a warning; everything below still works, but only
# words in common will match.

# %%
from labkit import get_embedder

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    embedder = get_embedder()
print("embedder:", type(embedder).__name__)
for w in caught:
    print("warning:", str(w.message)[:90], "...")

texts = ["SSH brute force from external IP",
         "SSH brute force against a jump host",          # shares words
         "many failed password attempts on sshd",        # same meaning, different words
         "disk almost full on /var"]                     # unrelated
vecs = torch.tensor(embedder.embed_documents(texts))
print(vecs.shape)
sim = nn.functional.cosine_similarity(vecs[0], vecs[1:], dim=-1)
for t, v in zip(texts[1:], sim.tolist()):
    print(f"{v:5.2f}  {t}")
# hashing fallback: only the first pair scores > 0. A real model also scores the second pair high.

# %% [markdown]
# ## 6. Independent exercise B (8 min) — a runbook search tool
#
# 1. Split every `data/runbooks/*.md` file into **sections** at the `## ` headings. For each section
#    keep a dict `{"file": ..., "section": heading, "text": "<runbook title> - <heading>\n<body>"}`
#    (the title line is the first line without `# `; including it gives each chunk context).
#    The text before the first `## ` (title, owner) can be skipped.
# 2. Embed all section texts once → `doc_vecs` (a float tensor, one row per section).
# 3. Write `search_runbooks(query, k=3)` returning a list of `(score, file, section)` tuples,
#    best first: embed the query, cosine similarity against `doc_vecs`, `torch.topk`.

# %%
sections = []
### BEGIN SOLUTION
for path in sorted((DATA_DIR / "runbooks").glob("*.md")):
    text = path.read_text()
    title = text.splitlines()[0].lstrip("# ").strip()
    for chunk in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = chunk.partition("\n")
        sections.append({"file": path.name, "section": heading.strip(),
                         "text": f"{title} - {heading.strip()}\n{body.strip()}"})
doc_vecs = torch.tensor(embedder.embed_documents([s["text"] for s in sections]), dtype=torch.float32)
### END SOLUTION

print(len(sections), "sections from", len({s["file"] for s in sections}), "runbooks · vectors", tuple(doc_vecs.shape))
check(len({s["file"] for s in sections}) == 12 and len(sections) >= 24, "every runbook split into sections")
check(doc_vecs.shape[0] == len(sections), "one vector per section")

# %%
def search_runbooks(query, k=3):
    """Return the k most similar runbook sections as (score, file, section), best first."""
    ### BEGIN SOLUTION
    q = torch.tensor(embedder.embed_query(query), dtype=torch.float32)
    scores = nn.functional.cosine_similarity(doc_vecs, q.unsqueeze(0), dim=1)
    top = torch.topk(scores, k=min(k, len(sections)))
    return [(round(float(sc), 3), sections[i]["file"], sections[i]["section"])
            for sc, i in zip(top.values.tolist(), top.indices.tolist())]
    ### END SOLUTION


for q in ["many failed password attempts from one source IP", "WAN link utilisation above 80%",
          "CRC errors on interface", "filesystem almost full on a Linux server"]:
    print(f"{q!r}")
    for hit in search_runbooks(q):
        print("   ", hit)

hits = search_runbooks("many failed password attempts from one source IP")
check(len(hits) == 3 and hits[0][0] >= hits[1][0] >= hits[2][0], "three results, best first")
check(hits[0][1].startswith("RB-001"), "brute-force query finds RB-001")
check(search_runbooks("WAN link utilisation above 80%")[0][1].startswith("RB-003"), "saturation query finds RB-003")
check(search_runbooks("CRC errors on interface", k=1)[0][1].startswith("RB-002"), "k=1 works, errors → RB-002")

# %% [markdown]
# **Keyword vs meaning.** Try `search_runbooks("link is congested")` and
# `search_runbooks("someone keeps guessing the root password")`. With the hashing fallback only shared
# words count, so results are hit-and-miss. A real embedding model (the lab's MiniLM) puts
# *congested* next to *saturation* and *guessing passwords* next to *brute force*, and finds RB-003 and
# RB-001 although no word matches. That is why the agent in 2.5 uses embeddings for retrieval (RAG):
# engineers never phrase a question the way the runbook author did.

# %%
for q in ["link is congested", "someone keeps guessing the root password"]:
    print(q, "->", search_runbooks(q, k=2))

# %% [markdown]
# ## ⭐ Stretch — an autoencoder as an anomaly detector
#
# An **autoencoder** squeezes its input through a narrow middle layer and tries to rebuild it. Trained
# on (mostly) normal data, it rebuilds normal samples well and unusual ones badly: the
# **reconstruction error** is an anomaly score — no labels needed, like IsolationForest in 2.2.
#
# 1. Build per-sample features for all interfaces (given below), standardise them.
# 2. Define `ae = nn.Sequential(Linear(4, 8), ReLU, Linear(8, 2), ReLU, Linear(2, 8), ReLU, Linear(8, 4))`
#    and train it for 3 epochs with `MSELoss` (target = input), batch size 1024.
# 3. `score` = mean squared reconstruction error per sample (a NumPy array); flag the top 1 %.
#    The evaluation cell counts how many labelled events contain a flagged sample.

# %%
m = metrics.sort_values(["hostname", "timestamp"]).reset_index(drop=True)
m["in_util_pct"] = m.groupby("hostname")["in_util_pct"].ffill()
m["hour"], m["weekend"] = m["timestamp"].dt.hour, m["timestamp"].dt.dayofweek >= 5
m["util_dev"] = m["in_util_pct"] - m.groupby(["hostname", "weekend", "hour"])["in_util_pct"].transform("median")
m["util_dev_30m"] = m.groupby("hostname")["util_dev"].transform(lambda s: s.rolling(6, min_periods=1).mean())
m["err_30m"] = m.groupby("hostname")["in_errors"].transform(lambda s: s.rolling(6, min_periods=1).mean())
feats = m[["util_dev", "util_dev_30m", "in_errors", "err_30m"]]
Z = torch.tensor(((feats - feats.mean()) / feats.std()).to_numpy(), dtype=torch.float32)

torch.manual_seed(42)
### BEGIN SOLUTION
ae = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2), nn.ReLU(),
                   nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 4))
opt = torch.optim.Adam(ae.parameters(), lr=1e-2)
mse = nn.MSELoss()
for epoch in range(3):
    for (zb,) in DataLoader(TensorDataset(Z), batch_size=1024, shuffle=True):
        opt.zero_grad()
        loss = mse(ae(zb), zb)
        loss.backward()
        opt.step()
ae.eval()
with torch.no_grad():
    score = ((ae(Z) - Z) ** 2).mean(dim=1).numpy()
### END SOLUTION

flag = score >= np.quantile(score, 0.99)
labels = pd.read_csv(DATA_DIR / "metrics" / "anomaly_labels.csv", parse_dates=["start", "end"])
detected = [flag[((m["hostname"] == ev.hostname) & m["timestamp"].between(ev.start, ev.end)).to_numpy()].any()
            for ev in labels.itertuples()]
print(f"autoencoder: {np.mean(detected):.0%} of {len(labels)} labelled events contain a flagged sample")
check(score.shape == (len(m),) and np.mean(detected) >= 0.6, "autoencoder finds most anomalies")

# %% [markdown]
# ## Wrap-up
#
# - Tensors = NumPy arrays + gradients. Training = loss → `backward()` → optimizer `step()`, repeated.
# - `nn.Module` subclasses define networks; standardise inputs, use `pos_weight` for rare classes,
#   and evaluate exactly like any other model (same split, same metrics as 2.2).
# - On small tabular data, a simple model is often as good and far easier to explain.
# - Pretrained **embeddings** turn text into vectors; cosine similarity finds text with similar
#   meaning. `search_runbooks()` is your first retrieval tool.
#
# **Next (2.4):** the biggest pretrained networks of all — large language models — through an API.
