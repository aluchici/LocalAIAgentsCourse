# %% [markdown]
# # 2.2 Machine learning with scikit-learn
#
# **Day 2 · 60 min** — demo 12 · guided 25 · independent 15 · wrap-up 3 (+ buffer)
#
# **You will:** use the three ML workhorses on ops data — **forecasting** (when will the Branch 03
# WAN link saturate?), **anomaly detection** (odd interface behaviour, no labels needed) and
# **classification** (which hosts will have an incident next week?) — and evaluate each one
# honestly: time-based splits, baselines, precision/recall instead of accuracy.
#
# **Running project:** you save the host-risk model to `models/host_risk.joblib`. The Ops Assistant
# agent (2.5, 2.7) loads exactly this file to score hosts every week.
#
# > Exercises marked ⭐ are stretch goals for faster participants. A green ✅ means your answer passed.

# %% [markdown]
# ## The scikit-learn pattern (2 min)
#
# Every scikit-learn model works the same way:
#
# ```python
# model = SomeModel(settings)     # 1. choose a model
# model.fit(X_train, y_train)     # 2. learn from examples (X = feature table, y = answer column)
# model.predict(X_new)            # 3. use it on new rows (or predict_proba for a probability)
# ```
#
# The hard part is never the `fit` line. It is choosing features, splitting data so the test is
# fair, and picking a metric that matches the business question.

# %%
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from labkit import DATA_DIR, MODELS_DIR, OUTPUT_DIR, check

MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
LAB_NOW = pd.Timestamp("2026-10-19", tz="UTC")
print("scikit-learn", sklearn.__version__)

metrics = pd.read_csv(DATA_DIR / "metrics" / "interface_metrics.csv", parse_dates=["timestamp"])
metrics = metrics.sort_values(["hostname", "timestamp"]).reset_index(drop=True)
metrics["in_util_pct"] = metrics.groupby("hostname")["in_util_pct"].ffill()   # fill the few NaNs (2.1)
print(metrics.shape)

# %% [markdown]
# ## 1. Demo: forecasting the Branch 03 WAN link (instructor, 6 min)
#
# From 2.1: daily peak utilisation of `br03-rtr-01 GigabitEthernet0/0/0` climbs every week, with
# weekend dips. **Linear regression** fits a straight line: `peak ≈ b + slope·day + w·is_weekend`.
#
# **Never shuffle a time series** for testing: a random split lets the model peek at the future.
# Train on the first 3 weeks, test on the last week — exactly how we would use it in real life.
# And always compare with a **naive baseline** ("same as the same day last week").

# %%
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


def daily_peaks(hostname):
    """Daily peak utilisation of one link + the features our regression uses."""
    s = metrics.loc[metrics["hostname"] == hostname].set_index("timestamp")["in_util_pct"]
    d = s.resample("D").max().to_frame("peak")
    d["day"] = np.arange(len(d))                          # 0, 1, 2, ... days since start
    d["is_weekend"] = (d.index.dayofweek >= 5).astype(int)
    return d


br03 = daily_peaks("br03-rtr-01")
train, test = br03.iloc[:21], br03.iloc[21:]              # 3 weeks train, last week test
FEATS = ["day", "is_weekend"]

reg = LinearRegression().fit(train[FEATS], train["peak"])
pred = reg.predict(test[FEATS])
naive = br03["peak"].shift(7).iloc[21:]                   # same weekday, previous week

print(f"slope {reg.coef_[0]:+.2f} %/day · weekend effect {reg.coef_[1]:+.1f} % · intercept {reg.intercept_:.1f}")
print(f"test MAE: regression {mean_absolute_error(test['peak'], pred):.1f} pts · naive {mean_absolute_error(test['peak'], naive):.1f} pts")
pd.DataFrame({"actual": test["peak"], "forecast": pred.round(1), "naive": naive}).round(1)

# %% [markdown]
# MAE (mean absolute error) is in the same unit as the target: "on average we are N
# percentage points off". Note that utilisation cannot exceed 100 %: once the link is full the
# measured peak flattens, so the real demand is **higher** than what we see.
#
# ### Exercise 1 — when does the trend cross 80 % and 90 %?
#
# RB-003: *"Fit a trend to estimate when the link will cross 90 % ... request an upgrade when the
# forecast shows saturation within 10 weeks."*
#
# 1. Refit `LinearRegression` on **all 28 days** (`br03`), store it in `full`.
# 2. For a weekday, `peak = intercept + slope·day`. Solve for the day where the line reaches a
#    level `L`: `day = (L - intercept) / slope`, convert it to a date (`br03.index[0] + pd.Timedelta(days=...)`).
# 3. Store the dates in `cross_80`, `cross_90`, and `request_upgrade` = is `cross_90` earlier than
#    `LAB_NOW + 10 weeks`?

# %%
### BEGIN SOLUTION
full = LinearRegression().fit(br03[FEATS], br03["peak"])
slope, intercept = full.coef_[0], full.intercept_


def crossing_date(level):
    return br03.index[0] + pd.Timedelta(days=(level - intercept) / slope)


cross_80, cross_90 = crossing_date(80), crossing_date(90)
request_upgrade = cross_90 < LAB_NOW + pd.Timedelta(weeks=10)
### END SOLUTION

print(f"trend slope {full.coef_[0]:+.2f} %/day ≈ {full.coef_[0] * 7:+.1f} % per week")
print("weekday trend crosses 80 % on", cross_80.date(), "and 90 % on", cross_90.date())
print("RB-003 says request an upgrade:", request_upgrade)

check(0.5 < full.coef_[0] < 1.5, "slope of roughly +1 % per day", hint="fit on br03[FEATS], br03['peak']")
check(cross_80 < cross_90 < LAB_NOW + pd.Timedelta(weeks=10), "crossing dates in the right order and soon",
      hint="day = (level - intercept) / slope")
check(bool(request_upgrade), "Branch 03 needs a capacity request now")

# %% [markdown]
# Both dates are already in the past: the forecast confirms what users feel. The useful question
# for a capacity team is **which link is next**.
#
# ### Exercise 2 — capacity forecast for every WAN link
#
# Complete `weeks_to_level(hostname, level=90)`: fit the same regression on that link's daily peaks
# and return the number of **weeks from `LAB_NOW`** until the weekday trend reaches `level`
# (negative = already crossed). Return `np.inf` if the slope is ≤ 0 (never). Build the table `cap`.

# %%
def weeks_to_level(hostname, level=90):
    d = daily_peaks(hostname)
    ### BEGIN SOLUTION
    m = LinearRegression().fit(d[FEATS], d["peak"])
    slope = m.coef_[0]
    if slope <= 0:
        return np.inf
    cross_day = (level - m.intercept_) / slope
    cross = d.index[0] + pd.Timedelta(days=cross_day)
    return (cross - LAB_NOW) / pd.Timedelta(weeks=1)
    ### END SOLUTION


wan_links = sorted(metrics.loc[metrics["link_type"] == "wan", "hostname"].unique())
cap = pd.DataFrame({"weeks_to_80": [weeks_to_level(h, 80) for h in wan_links],
                    "weeks_to_90": [weeks_to_level(h, 90) for h in wan_links]},
                   index=wan_links).sort_values("weeks_to_90").round(1)
cap["request_upgrade"] = cap["weeks_to_90"] < 10
print(cap)

check(cap.index[0] == "br03-rtr-01" and cap.loc["br03-rtr-01", "weeks_to_90"] < 0, "br03 is first and already past 90 %")
check(cap.loc["dc1-fw-01", "weeks_to_90"] > 52, "a flat link is far from saturation")
check(cap["request_upgrade"].sum() <= 3, "only a few links need a request",
      hint="return weeks from LAB_NOW: (cross - LAB_NOW) / pd.Timedelta(weeks=1)")

# %% [markdown]
# > A straight line over 4 weeks is a rough tool: it says nothing about Christmas or a new branch
# > application. Use it to **rank** links and start the conversation, then let a human decide.

# %% [markdown]
# ## 2. Anomaly detection with IsolationForest (guided, 12 min)
#
# We want to spot odd interface behaviour (error bursts, sudden traffic spikes, a link that goes
# flat) **without labels**. An `IsolationForest` builds random trees that split the data; unusual
# points are isolated in few splits and get a high anomaly score. `contamination=0.01` means
# "flag the most unusual 1 % of points".
#
# Features matter more than the algorithm. Raw utilisation is useless (80 % at 14:00 on a branch
# WAN link is normal, 80 % at 03:00 is not), so we compare each sample with the **typical value
# for that link at that hour** (weekday vs weekend), and add 30-minute rolling means.

# %%
m = metrics.copy()
m["hour"] = m["timestamp"].dt.hour
m["weekend"] = m["timestamp"].dt.dayofweek >= 5
typical = m.groupby(["hostname", "weekend", "hour"])["in_util_pct"].transform("median")
m["util_dev"] = m["in_util_pct"] - typical                       # + = busier than usual, - = quieter
g = m.groupby("hostname")
m["util_dev_30m"] = g["util_dev"].transform(lambda s: s.rolling(6, min_periods=1).mean())
m["err_30m"] = g["in_errors"].transform(lambda s: s.rolling(6, min_periods=1).mean())
ANOM_FEATS = ["util_dev", "util_dev_30m", "in_errors", "err_30m"]
m[ANOM_FEATS].describe().round(1)

# %% [markdown]
# The file `anomaly_labels.csv` lists the anomalies that were injected into the data. We do **not**
# train on it — we only use it to grade the detector, like an exam answer key. The helper below
# counts an event as **detected** if at least one flagged sample falls inside it, and groups
# consecutive flagged samples into **alerts** to estimate how many alerts an on-call engineer would get.

# %%
labels = pd.read_csv(DATA_DIR / "metrics" / "anomaly_labels.csv", parse_dates=["start", "end"])
print(labels["type"].value_counts().to_dict(), "·", len(labels), "events")

in_event = pd.Series(False, index=m.index)
for ev in labels.itertuples():
    in_event |= (m["hostname"] == ev.hostname) & m["timestamp"].between(ev.start, ev.end)


def evaluate(flag):
    """flag: boolean Series aligned with m. Returns event recall, alert count and alert precision."""
    detected = [flag[(m["hostname"] == ev.hostname) & m["timestamp"].between(ev.start, ev.end)].any()
                for ev in labels.itertuples()]
    new_alert = flag & ~flag.groupby(m["hostname"]).shift(fill_value=False)
    alert_id = new_alert.groupby(m["hostname"]).cumsum()
    alerts = in_event[flag].groupby([m.loc[flag, "hostname"], alert_id[flag]]).any()
    return {"events_detected": round(float(np.mean(detected)), 2), "alerts": int(len(alerts)),
            "alert_precision": round(float(alerts.mean()), 2) if len(alerts) else 0.0}

# %% [markdown]
# ### Exercise 3 — fit the detector, then make it usable for on-call
#
# 1. Fit `IsolationForest(n_estimators=100, contamination=0.01, random_state=42)` on `m[ANOM_FEATS]`.
#    `predict` returns `-1` for anomalies: store `raw_flag = pd.Series(pred == -1, index=m.index)`.
# 2. Evaluate it. You will see it finds the events but raises far too many alerts.
# 3. A classic monitoring trick: only alert when **3 consecutive samples** (15 min) are flagged.
#    Per host: `raw_flag.groupby(m["hostname"]).transform(lambda s: s.rolling(3).sum() >= 3)` → `persist_flag`.

# %%
from sklearn.ensemble import IsolationForest

### BEGIN SOLUTION
iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=2)
raw_flag = pd.Series(iso.fit(m[ANOM_FEATS]).predict(m[ANOM_FEATS]) == -1, index=m.index)
persist_flag = raw_flag.groupby(m["hostname"]).transform(lambda s: s.rolling(3).sum() >= 3)
### END SOLUTION

raw_res, persist_res = evaluate(raw_flag), evaluate(persist_flag)
print("every flagged point :", raw_res)
print("3 in a row (15 min) :", persist_res)

check(0.005 < raw_flag.mean() < 0.02, "about 1 % of samples flagged", hint="contamination=0.01; predict() == -1")
check(raw_res["events_detected"] >= 0.8, "detector finds most injected events")
check(persist_res["alerts"] < raw_res["alerts"] / 3 and persist_res["alert_precision"] > raw_res["alert_precision"],
      "persistence rule cuts alert noise", hint="rolling(3).sum() >= 3 inside groupby('hostname')")

# %%
alerts_by_host = m.loc[persist_flag & ~in_event, "hostname"].value_counts().head(5)
print("flagged samples that are NOT in the answer key, by host:\n", alerts_by_host)

# %% [markdown]
# **Be honest about the numbers.** "Events detected" alone is easy to max out (flag everything!).
# Report it together with the number of alerts per month and how many were real. Look at the
# "false" alerts too: on `br03-rtr-01` they are the capacity trend from exercise 1 — not in the
# answer key, but definitely worth a ticket.

# %% [markdown]
# ## 3. Classification: which hosts will have an incident next week? (demo, 4 min)
#
# `host_weeks.csv` has 26 weeks × 240 hosts of the features you built in 2.1, plus the label
# `incident_next_week` (1 = the host had an incident the following week). About 12 % are positive.
#
# Split **by week**: train on weeks 1–18, choose settings on weeks 19–22 (**validation**), and
# report the final result once on weeks 23–26 (**test**). Rows of the same week never end up on
# both sides.

# %%
from ops_toolkit.features import NUMERIC_FEATURES, add_derived

hw = add_derived(pd.read_csv(DATA_DIR / "ml" / "host_weeks.csv"))
TARGET = "incident_next_week"
weeks = sorted(hw["week_start"].unique())
tr = hw[hw["week_start"].isin(weeks[:18])]
va = hw[hw["week_start"].isin(weeks[18:22])]
te = hw[hw["week_start"].isin(weeks[22:])]
X_tr, y_tr = tr[NUMERIC_FEATURES], tr[TARGET]
X_va, y_va = va[NUMERIC_FEATURES], va[TARGET]
X_te, y_te = te[NUMERIC_FEATURES], te[TARGET]

print(len(weeks), "weeks ·", NUMERIC_FEATURES)
print(f"train {len(tr)} rows · valid {len(va)} · test {len(te)} · positive rate {y_tr.mean():.1%}")

# %% [markdown]
# ### Exercise 4 — the accuracy trap
#
# A model that **always says "no incident"** is right ~88 % of the time — and useless.
# Fit a `DummyClassifier(strategy="most_frequent")` on the training set and compute, on validation:
# `dummy_acc` (accuracy) and `dummy_recall` (share of real incidents it catches).

# %%
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

### BEGIN SOLUTION
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
dummy_acc = accuracy_score(y_va, dummy.predict(X_va))
dummy_recall = recall_score(y_va, dummy.predict(X_va), zero_division=0)
### END SOLUTION

print(f"always-'no': accuracy {dummy_acc:.1%} · recall {dummy_recall:.0%}")
check(dummy_acc > 0.8, "high accuracy...", hint="accuracy_score(y_va, dummy.predict(X_va))")
check(dummy_recall == 0, "...while catching zero incidents")

# %% [markdown]
# Better metrics for rare events:
#
# - **precision** — of the hosts we flag, how many really had an incident? (wasted effort)
# - **recall** — of the real incidents, how many did we flag? (missed problems)
# - **PR-AUC** (`average_precision_score`) — precision/recall over *all* thresholds, one number.
#   A random model scores the positive rate (~0.12); higher is better.
#
# `class_weight="balanced"` tells the model that a missed incident costs more than a false alarm
# (here about 7×), instead of ignoring the rare class.

# %% [markdown]
# ### Exercise 5 — logistic regression vs random forest
#
# Fit both models with `class_weight="balanced"`:
#
# - `logreg` = `make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))`
#   (scaling inside the pipeline: features in different units, e.g. days vs counts);
# - `forest` = `RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=2)`.
#
# Store the PR-AUC on validation (`predict_proba(X_va)[:, 1]`) in the dict `pr_auc`.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

### BEGIN SOLUTION
logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                random_state=42, n_jobs=2)
pr_auc = {}
for name, model in [("logreg", logreg), ("forest", forest)]:
    model.fit(X_tr, y_tr)
    pr_auc[name] = average_precision_score(y_va, model.predict_proba(X_va)[:, 1])
### END SOLUTION

print({k: round(v, 3) for k, v in pr_auc.items()}, "· random model ≈", round(y_va.mean(), 3))
for name, model in [("logreg", logreg), ("forest", forest)]:
    p = model.predict(X_va)
    print(f"\n{name} at the default 0.5 threshold: precision {precision_score(y_va, p):.2f} recall {recall_score(y_va, p):.2f}")
    print(pd.DataFrame(confusion_matrix(y_va, p), index=["real: no", "real: yes"], columns=["pred: no", "pred: yes"]))

check(set(pr_auc) == {"logreg", "forest"}, "both models evaluated")
check(all(v > 2.5 * y_va.mean() for v in pr_auc.values()), "both beat a random model by far (PR-AUC)",
      hint="average_precision_score(y_va, model.predict_proba(X_va)[:, 1])")

# %%
coefs = pd.Series(logreg[-1].coef_[0], index=NUMERIC_FEATURES).sort_values()
importances = pd.Series(forest.feature_importances_, index=NUMERIC_FEATURES).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
coefs.plot.barh(ax=axes[0], title="logistic regression: coefficient (scaled)")
importances.plot.barh(ax=axes[1], title="random forest: feature importance")
plt.tight_layout()
plt.show()

# %% [markdown]
# Both models agree on what drives risk. Their PR-AUC is close; the logistic regression is faster,
# smaller and easy to explain to an auditor ("each extra failed login adds this much"), so in a
# bank it is a good default. Choose the forest only if it is clearly better on validation.

# %% [markdown]
# ### Exercise 6 — choose a threshold the team can handle
#
# The default 0.5 threshold is arbitrary. The ops team can investigate about **20 hosts per week**.
# On validation, try thresholds from 0.30 to 0.95 (step 0.01) for your chosen model (`chosen = logreg`)
# and pick the **lowest** threshold that flags **at most 20 hosts per week on average**
# (validation has 4 weeks). Store it in `threshold` (a plain Python `float`).

# %%
chosen = logreg
p_va = chosen.predict_proba(X_va)[:, 1]
n_weeks_va = va["week_start"].nunique()

### BEGIN SOLUTION
threshold = None
for t in np.arange(0.30, 0.96, 0.01):
    if (p_va >= t).sum() / n_weeks_va <= 20:
        threshold = float(round(t, 2))
        break
### END SOLUTION

flag_va = p_va >= threshold
print(f"threshold {threshold} → {flag_va.sum() / n_weeks_va:.1f} hosts/week · "
      f"precision {precision_score(y_va, flag_va):.2f} · recall {recall_score(y_va, flag_va):.2f}")
check(isinstance(threshold, float) and 0.3 <= threshold <= 0.95, "threshold chosen")
check((p_va >= threshold).sum() / n_weeks_va <= 20 and (p_va >= threshold - 0.02).sum() / n_weeks_va > 15,
      "at most 20 hosts per week, and not much lower", hint="loop from low to high and stop at the first that fits")

# %% [markdown]
# ## 4. Independent exercise (15 min) — final test, package, reload, score this week
#
# 1. **Test once:** compute on the test weeks (`X_te`, `y_te`) the PR-AUC, and precision/recall at
#    your threshold. Put them in a dict `test_metrics` with keys `average_precision`, `precision`,
#    `recall`, `base_rate` (plain floats, rounded to 3).
# 2. **Package** the artefact exactly as `ops_toolkit/risk.py` documents, and save it with
#    `joblib.dump` to `MODELS_DIR / "host_risk.joblib"`:
#    `{"model", "features", "threshold", "metrics", "trained_at", "trained_by": "participant"}`.
#    The model must accept the **raw** `NUMERIC_FEATURES` columns (our pipeline already scales inside).
# 3. **Reload** it with `joblib.load` and score the current week:
#    `score_hosts(build_host_features(), artefact)` → `scored`.

# %%
from ops_toolkit.features import build_host_features
from ops_toolkit.risk import score_hosts

### BEGIN SOLUTION
p_te = chosen.predict_proba(X_te)[:, 1]
test_metrics = {"average_precision": round(float(average_precision_score(y_te, p_te)), 3),
                "precision": round(float(precision_score(y_te, p_te >= threshold)), 3),
                "recall": round(float(recall_score(y_te, p_te >= threshold)), 3),
                "base_rate": round(float(y_te.mean()), 3)}
artefact = {"model": chosen, "features": list(NUMERIC_FEATURES), "threshold": threshold,
            "metrics": test_metrics,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "trained_by": "participant"}
joblib.dump(artefact, MODELS_DIR / "host_risk.joblib")

loaded = joblib.load(MODELS_DIR / "host_risk.joblib")
scored = score_hosts(build_host_features(), loaded)
### END SOLUTION

print("test metrics:", test_metrics)
print("high-risk hosts this week:", int(scored["high_risk"].sum()))
print(scored[["hostname", "role", "criticality", "risk_score", "high_risk"]].head(8).to_string(index=False))

check(set(test_metrics) >= {"average_precision", "precision", "recall", "base_rate"}
      and test_metrics["average_precision"] > 2 * test_metrics["base_rate"], "honest test metrics")
check(set(loaded) == {"model", "features", "threshold", "metrics", "trained_at", "trained_by"}
      and loaded["trained_by"] == "participant" and loaded["features"] == NUMERIC_FEATURES, "artefact follows the contract")
check(hasattr(loaded["model"], "predict_proba") and isinstance(loaded["threshold"], float), "model and threshold usable")
check(len(scored) == 240 and scored["risk_score"].between(0, 1).all() and 0 < scored["high_risk"].sum() <= 60,
      "current week scored with the saved model", hint="score_hosts(build_host_features(), loaded)")

# %% [markdown]
# The test numbers are what you put in the model card: *"Flags ~20 hosts a week; about X in 10 flags
# is a real incident (vs 1 in 8 by chance), and it catches about Y % of incidents."* That is
# honest and actionable. The agent in 2.5 will call `score_hosts` with this file — and a human
# still decides what to do with each flag.
#
# Notice that this week flags **more** hosts than the ~20 we planned for. Compare
# `scored["days_since_patch"].mean()` with `hw["days_since_patch"].mean()`: the fleet is less
# patched than in the training history. That is **data drift** — watch the number of flags every
# week, and retrain or re-tune the threshold when the world changes.

# %% [markdown]
# ## ⭐ Stretch — route tickets by category from their text
#
# Tickets arrive as free text. Train a router: `TfidfVectorizer` turns text into word-weight
# vectors, `LogisticRegression` learns which words mean which category. Use
# `short_description + " " + description`, a **stratified** split (`train_test_split(...,
# stratify=y, test_size=0.25, random_state=42)`) because classes are imbalanced, and print a
# `classification_report`. Store the macro-averaged F1 in `macro_f1`.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

tickets = pd.read_csv(DATA_DIR / "tickets" / "incidents.csv")
print(tickets["category"].value_counts(normalize=True).round(2).to_dict())

### BEGIN SOLUTION
text = tickets["short_description"] + " " + tickets["description"]
t_tr, t_te, c_tr, c_te = train_test_split(text, tickets["category"], test_size=0.25,
                                          stratify=tickets["category"], random_state=42)
router = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                       LogisticRegression(max_iter=2000, class_weight="balanced"))
router.fit(t_tr, c_tr)
c_pred = router.predict(t_te)
print(classification_report(c_te, c_pred))
macro_f1 = f1_score(c_te, c_pred, average="macro")
### END SOLUTION

print("routed:", router.predict(["CRC errors increasing on uplink, users report packet loss"])[0])
check(macro_f1 > 0.8, f"macro F1 = {macro_f1:.2f}")

# %% [markdown]
# Near-perfect scores are a warning sign, not a victory: these synthetic tickets come from a
# few templates. Real tickets are messier; expect lower scores, check the confusion between
# similar classes (network vs capacity), and keep a human in the loop for low-confidence routes.

# %% [markdown]
# ## Wrap-up
#
# - Same pattern every time: `fit` → `predict`/`predict_proba` → evaluate against a **baseline**.
# - Time series and weekly data: split by **time**, never shuffle.
# - Rare events: accuracy lies; use precision, recall, PR-AUC, and pick the threshold from the
#   team's real capacity. Report test metrics once, honestly.
# - Ship the whole `Pipeline` (scaling included) with `joblib`, with metadata (threshold, metrics, who/when).
#
# **Next (2.3):** the same ideas with PyTorch — gradient descent by hand, a small neural network,
# and embedding models for searching runbooks.
