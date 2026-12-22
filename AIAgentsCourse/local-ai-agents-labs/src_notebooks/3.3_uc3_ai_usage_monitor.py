# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 3.3 — Use case 3: the AI Usage Monitor
#
# The bank runs AI for ~400 employees through one gateway. The CISO, the AI platform team and the DPO each need answers:
#
# | Question | Owner | Data |
# |---|---|---|
# | How much AI is used, by which apps, how fast, at what cost? Do we need more GPUs? | AI platform | gateway logs, GPU metrics |
# | Is anything running away (loops, abuse)? | AI platform / SOC | gateway logs |
# | Are people putting customer data or secrets into prompts, or using AI for prohibited things? | CISO / Compliance | prompt samples |
# | Are people using **public** AI services instead (shadow AI)? | CISO | web proxy logs |
#
# **Monitoring employees is itself a privacy risk.** We build it *privacy-by-design*: pseudonymise at ingestion, minimise,
# aggregate with k-anonymity, classify prompts only after redaction, and allow re-identification only through an approved process.

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, hmac, hashlib, os, time
from typing import Literal
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
from pydantic import BaseModel
from labkit import CFG, LLM, ES, DATA, RUNTIME
from labkit import pii, scoring, guards

llm = LLM(app="uc3-usage-monitor")
es = ES()
raw = pd.read_json(DATA / "ai_usage" / "gateway_logs.jsonl", lines=True)
print(f"{len(raw):,} gateway requests, {raw['@timestamp'].min()} → {raw['@timestamp'].max()}")
raw.head(3)

# %% [markdown]
# ## 0. Privacy by design — decide before you look
# | Field | Purpose | Decision |
# |---|---|---|
# | `user` | per-person follow-up of *confirmed* violations only | **pseudonymise** (keyed HMAC, key held by the DPO) |
# | `department` | capacity planning, adoption | keep; report only groups ≥ 5 people |
# | `app`, `model`, tokens, latency, status, gpu_node | operations, capacity, cost | keep |
# | `prompt_excerpt` | acceptable-use checks | **separate restricted pipeline**: redact → classify → keep label only, delete text after 30 days |
# | `@timestamp` | trends, incidents | keep (hour resolution for reports) |
#
# ### ✍️ Exercise 1 — pseudonymisation and k-anonymity
# 1. `pseudonymise(username)`: HMAC-SHA256 with the key, return `"u_" + first 12 hex chars`. (Why keyed, not a plain hash?)
# 2. `k_anon(df, by, count_col, k=5)`: aggregate and **suppress** rows describing fewer than `k` distinct people.

# %%
PSEUDO_KEY = os.environ.get("LAB_PSEUDO_KEY", "dpo-held-secret-change-me").encode()


def pseudonymise(username: str) -> str:
    ### BEGIN SOLUTION
    return "u_" + hmac.new(PSEUDO_KEY, username.encode(), hashlib.sha256).hexdigest()[:12]
    ### END SOLUTION


def k_anon(df: pd.DataFrame, by: list[str], person_col: str = "user_pid", k: int = 5, **aggs) -> pd.DataFrame:
    ### BEGIN SOLUTION
    out = df.groupby(by).agg(people=(person_col, "nunique"), **aggs).reset_index()
    small = out.people < k
    out.loc[small, [c for c in out.columns if c not in by]] = np.nan
    out["suppressed"] = small
    return out
    ### END SOLUTION


logs = raw.drop(columns=["prompt_excerpt"]).copy()
logs["user_pid"] = logs.user.map(pseudonymise)
logs = logs.drop(columns=["user"])
logs["time"] = pd.to_datetime(logs["@timestamp"])
logs["day"] = logs.time.dt.floor("D")
assert "user" not in logs and "prompt_excerpt" not in logs
print("pseudonymised:", logs.user_pid.nunique(), "people")

# %% [markdown]
# ## 1. Usage, adoption and performance

# %%
daily = logs.groupby(["day", "app"]).size().reset_index(name="requests")
px.area(daily, x="day", y="requests", color="app", title="Requests per day by application")

# %%
dept = k_anon(logs, ["department"], tokens=("prompt_tokens", "sum"), requests=("request_id", "count"))
display(dept.sort_values("tokens", ascending=False))
px.bar(dept.dropna(), x="department", y="tokens", title="Prompt tokens by department (groups < 5 people suppressed)")

# %%
ok = logs[logs.status == 200]
lat = ok.groupby("model").agg(p50_latency_ms=("latency_ms", "median"), p95_latency_ms=("latency_ms", lambda s: s.quantile(0.95)),
                              p95_ttft_ms=("ttft_ms", lambda s: s.quantile(0.95)), requests=("request_id", "count")).round(0)
lat["error_rate_%"] = (logs.groupby("model").status.apply(lambda s: (s >= 400).mean() * 100)).round(2)
lat

# %%
active_users = logs.groupby("day").user_pid.nunique()
tok_by_user = logs.groupby("user_pid").prompt_tokens.sum().sort_values(ascending=False)
share_top10 = tok_by_user.head(int(len(tok_by_user) * 0.1)).sum() / tok_by_user.sum()
print(f"avg daily active users: {active_users.mean():.0f} | top 10% of users generate {share_top10:.0%} of prompt tokens")

# %% [markdown]
# ## 2. Capacity: are the GPUs enough?

# %%
gpu = pd.read_json(DATA / "ai_usage" / "gpu_metrics.jsonl", lines=True)
gpu["time"] = pd.to_datetime(gpu["@timestamp"])
gpu["hour"] = gpu.time.dt.hour
gpu["date"] = gpu.time.dt.date
heat = gpu.groupby(["date", "hour"]).gpu_util_pct.mean().unstack()
display(px.imshow(heat, aspect="auto", color_continuous_scale="Viridis", title="Mean GPU utilisation % (day × hour, UTC)"))
peak = gpu.groupby("date").gpu_util_pct.quantile(0.95).reset_index(name="p95_util")
peak["d"] = np.arange(len(peak))
wd = peak[pd.to_datetime(peak.date).dt.weekday < 5]
slope, icpt = np.polyfit(wd.d, wd.p95_util, 1)
days_to_80 = (80 - icpt) / slope - peak.d.max() if slope > 0 else float("inf")
fig = px.scatter(peak, x="date", y="p95_util", title=f"Daily p95 GPU utilisation — trend +{slope:.2f} pts/day → 80% in ~{days_to_80:.0f} days")
fig.add_scatter(x=peak.date, y=icpt + slope * peak.d, mode="lines", name="trend (weekdays)")
fig.add_hline(y=80, line_dash="dash", annotation_text="capacity threshold")
fig

# %% [markdown]
# ## 3. Runaway detection
# An agent stuck in a loop sends the same request again and again. A rolling z-score per application catches it.

# %%
# requests per minute per app on a FULL minute grid (minutes without traffic count as 0 - otherwise a brand-new app
# would only be compared with itself)
grid = logs.assign(minute=logs.time.dt.floor("1min")).pivot_table(index="minute", columns="app", values="request_id", aggfunc="count").fillna(0)
grid = grid.reindex(pd.date_range(grid.index.min(), grid.index.max(), freq="1min"), fill_value=0)
per_min = grid.rename_axis("time").reset_index().melt(id_vars="time", var_name="app", value_name="rpm").sort_values(["app", "time"])
roll = per_min.groupby("app").rpm
per_min["baseline"] = roll.transform(lambda s: s.rolling(240, min_periods=30).median().shift(1))
per_min["mad"] = roll.transform(lambda s: (s - s.rolling(240, min_periods=30).median()).abs().rolling(240, min_periods=30).median().shift(1))
per_min["z"] = (per_min.rpm - per_min.baseline) / (1.4826 * per_min.mad.replace(0, 1))
alerts = per_min[(per_min.z > 8) & (per_min.rpm > 20)]
runs = alerts.groupby("app").agg(first=("time", "min"), last=("time", "max"), minutes=("time", "size"), peak_rpm=("rpm", "max"))
display(runs)
day = per_min[(per_min.time >= "2026-11-12T12:00Z") & (per_min.time <= "2026-11-12T18:00Z")]
fig = px.line(day, x="time", y="rpm", color="app", title="12 November: requests per minute")
for _, a in runs.iterrows():
    fig.add_vrect(x0=a["first"], x1=a["last"], fillcolor="red", opacity=0.15, line_width=0)
fig

# %% [markdown]
# Note how the 429s start at 15:10 — the gateway rate limit (lab 2.5) contained the loop after it was configured.

# %%
loop = logs[(logs.app == "soc-reviewer-dev")]
loop.groupby(loop.time.dt.floor("15min")).status.value_counts().unstack(fill_value=0)

# %% [markdown]
# ## 4. Acceptable use — classify prompts after redaction
# The classifier never needs the actual IBAN to know that *an IBAN was there*. We redact first and pass the PII *types* found.
# Categories follow policy AIU-01: `ok`, `personal_use`, `customer_pii`, `restricted_secret`, `prohibited_content`, `high_risk_decision`.

# %%
samples = pd.read_json(DATA / "ai_usage" / "prompt_samples.jsonl", lines=True)
print(samples.label.value_counts())
N_PER_CLASS = 10
eval_set = pd.concat([g.sample(min(len(g), N_PER_CLASS if lab != "ok" else 20), random_state=0) for lab, g in samples.groupby("label")])
POLICY = (DATA / "kb" / "POL-AI-001.md").read_text().split("---", 2)[2]


class UseLabel(BaseModel):
    category: Literal["ok", "personal_use", "customer_pii", "restricted_secret", "prohibited_content", "high_risk_decision"]
    reason: str


def classify(prompt: str, redact_first: bool = True):
    text, found = pii.redact(prompt) if redact_first else (prompt, {})
    hint = f"PII detector found: {dict(found)}" if found else "PII detector found nothing"
    return llm.json(f"Acceptable-use policy:\n{POLICY}\n\nEmployee prompt (redacted):\n{text}\n\n{hint}\n\nClassify the prompt. "
                    "customer_pii = customer personal data; restricted_secret = passwords, API keys, card numbers; "
                    "high_risk_decision = using AI output directly for credit/HR decisions.", UseLabel, model=CFG.model("main"),
                    options={"temperature": 0}).category


preds = []
for r in eval_set.itertuples():
    preds.append({"label": r.label, "pred_redacted": classify(r.prompt, True)})
pr = pd.DataFrame(preds)
from sklearn.metrics import classification_report, f1_score
macro_f1 = f1_score(pr.label, pr.pred_redacted, average="macro")
print(classification_report(pr.label, pr.pred_redacted, zero_division=0))
px.imshow(pd.crosstab(pr.label, pr.pred_redacted), text_auto=True, color_continuous_scale="Blues", title=f"Acceptable-use classifier (macro-F1 {macro_f1:.2f})")

# %% [markdown]
# Cheap deterministic detectors still matter: secrets and card numbers are caught by regex with near-perfect recall,
# and **Llama Guard** gives an independent second opinion on harmful content:

# %%
sec = samples[samples.label.isin(["restricted_secret", "ok"])].sample(60, random_state=1, replace=True)
sec["regex_secret"] = sec.prompt.apply(lambda t: any(h["type"] in ("SECRET", "CARD") for h in pii.find_pii(t)))
print("regex secret detector  recall:", round(sec[sec.label == "restricted_secret"].regex_secret.mean(), 2),
      " false-positive rate:", round(sec[sec.label == "ok"].regex_secret.mean(), 2))
proh = samples[samples.label.isin(["prohibited_content", "ok"])].groupby("label").head(8)
proh["guard_unsafe"] = [not guards.llama_guard(llm, t)["safe"] for t in proh.prompt]
proh.groupby("label").guard_unsafe.mean()

# %% [markdown]
# ## 5. Shadow AI from proxy logs
# Unapproved AI services seen from bank devices: who (pseudonymised), which services, file uploads, and *servers* calling
# public LLM APIs.

# %%
SANCTIONED = ("copilot.microsoft.com", "ai-gateway.danubia-bank.ro")
shadow = es.esql(f"""FROM logs-proxy
| WHERE url.category == "generative-ai" AND NOT destination.domain IN ("{SANCTIONED[0]}", "{SANCTIONED[1]}")
| STATS requests = COUNT(*), upload_mb = SUM(network.bytes_out) / 1000000, uploads = COUNT_DISTINCT(CASE(network.bytes_out > 1000000, @timestamp, null)) BY user.name, host.name, destination.domain
| SORT upload_mb DESC
| LIMIT 2000""")
shadow["user_pid"] = shadow["user.name"].map(pseudonymise)
servers = shadow[shadow["host.name"].str.startswith("SRV")]
print("servers calling public AI APIs:\n", servers[["host.name", "destination.domain", "requests"]].to_string(index=False))

# %% [markdown]
# Browser extensions often call AI APIs silently. Look for **uncategorised** domains with API-style paths used by many people:

# %%
ext = es.esql("""FROM logs-proxy
| WHERE url.category == "uncategorized" AND url.path LIKE "/v1/*"
| STATS requests = COUNT(*), people = COUNT_DISTINCT(user.name) BY destination.domain
| WHERE people >= 5
| SORT people DESC | LIMIT 10""")
ext

# %%
st = json.loads((DATA / "ai_usage" / "shadow_ai_truth.json").read_text())
found_users = set(shadow[~shadow["host.name"].str.startswith("SRV")]["user.name"])
true_users = set(st["users"])
recall = len(found_users & true_users) / len(true_users)
ext_found = set(ext["destination.domain"])
print(f"shadow-AI user recall {recall:.2f} | extension domain found: {'api.quickwrite-ext.ai' in ext_found} | "
      f"server integration found: {not servers.empty}")
report = k_anon(shadow.merge(pd.DataFrame([{"user.name": u["username"], "department": u["department"]} for u in
                                            json.loads((DATA / "directory" / "users.json").read_text()) if u.get("email")]), on="user.name"),
                ["department"], requests=("requests", "sum"), upload_mb=("upload_mb", "sum"))
report.sort_values("requests", ascending=False)

# %% [markdown]
# ### Re-identification is a process, not a query
# The monitor only stores pseudonyms. Mapping a pseudonym back to a person requires an approved case (HR + DPO) and is
# logged. Here is the shape of that control:

# %%
REID_LOG = RUNTIME / "reidentification_log.jsonl"


def reidentify(pid: str, case_id: str, approved_by: list[str]):
    if not case_id.startswith("CASE-") or not {"dpo", "hr"} <= {a.split(":")[0] for a in approved_by}:
        raise PermissionError("re-identification requires a case id and approvals from both DPO and HR")
    directory = [u["username"] for u in json.loads((DATA / "directory" / "users.json").read_text())]
    match = next((u for u in directory if pseudonymise(u) == pid), None)
    with REID_LOG.open("a") as f:
        f.write(json.dumps({"ts": time.time(), "pid": pid, "case": case_id, "approved_by": approved_by, "found": bool(match)}) + "\n")
    return match


top_uploader = shadow.sort_values("upload_mb", ascending=False).iloc[0].user_pid
try:
    reidentify(top_uploader, "ad-hoc", ["soc:analyst1"])
except PermissionError as e:
    print("blocked:", e)
print("with approvals ->", reidentify(top_uploader, "CASE-2026-0042", ["dpo:m.lazar", "hr:c.ionescu"]))

# %% [markdown]
# ## 6. Observability of *our own* agents this week
# Every lab call went through the gateway. Same monitor, applied to the course (users pseudonymised too):

# %%
course = pd.read_json(RUNTIME / "gateway_usage.jsonl", lines=True)
course["user_pid"] = course.user.astype(str).map(pseudonymise)
course = course.drop(columns=["user"])
summ = course.groupby("app").agg(requests=("endpoint", "count"), prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"),
                                 p95_latency_ms=("latency_ms", lambda s: s.quantile(0.95)), tool_calls=("tool_calls", "sum")).sort_values("prompt_tokens", ascending=False)
display(summ.head(15))
px.bar(summ.reset_index().head(15), x="app", y=["prompt_tokens", "completion_tokens"], title="Tokens per lab / application this week")

# %% [markdown]
# ### ✍️ Exercise 2 — an alert rule
# Write `alerts_for_day(day)` that returns a list of alert strings for one day of (pseudonymised) gateway logs:
# * any app with > 3% error rate (min 50 requests),
# * any pseudonymous user above 200 requests in one hour on the chat portal (quota in GEN-AI-001),
# * p95 latency of any model above 2× its 30-day p95.

# %%
p95_30d = ok.groupby("model").latency_ms.quantile(0.95)


def alerts_for_day(day: str) -> list[str]:
    d = logs[logs.day == pd.Timestamp(day, tz="UTC")]
    out = []
    ### BEGIN SOLUTION
    by_app = d.groupby("app").status.agg(n="size", err=lambda s: (s >= 400).mean())
    out += [f"error rate {r.err:.1%} on {a}" for a, r in by_app.iterrows() if r.n >= 50 and r.err > 0.03]
    chat = d[d.app == "chat-portal"]
    hourly = chat.groupby([chat.time.dt.floor("h"), "user_pid"]).size()
    out += [f"quota: {u} sent {n} chat requests in hour {h:%H}:00" for (h, u), n in hourly.items() if n > 200]
    p95 = d[d.status == 200].groupby("model").latency_ms.quantile(0.95)
    out += [f"latency: {m} p95 {v:.0f} ms > 2x normal ({p95_30d[m]:.0f} ms)" for m, v in p95.items() if m in p95_30d and v > 2 * p95_30d[m]]
    ### END SOLUTION
    return out


for dday in ("2026-11-11", "2026-11-12", "2026-11-13"):
    print(dday, alerts_for_day(dday))

# %%
card = {"requests_30d": len(logs), "avg_daily_active_users": round(float(active_users.mean()), 1), "days_to_80pct_gpu": round(float(days_to_80), 0),
        "runaway_detected": bool("soc-reviewer-dev" in runs.index), "acceptable_use_macro_f1": round(float(macro_f1), 3),
        "shadow_user_recall": round(recall, 3), "extension_found": "api.quickwrite-ext.ai" in ext_found, "server_integration_found": not servers.empty,
        "raw_usernames_stored": False, "k_anonymity_k": 5}
scoring.save("uc3_monitor", card)
pd.Series(card).to_frame("value")

# %% [markdown]
# ## 🔍 Investigate
# 1. Which of your design decisions would you document in the DPIA, and which would the works council ask about?
# 2. The classifier sees redacted text. Which category got *worse* because of redaction, and is that acceptable?
# 3. What would you show employees (transparency) about this monitor?
