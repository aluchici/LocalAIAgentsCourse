# %% [markdown]
# # 2.1 Data analysis with pandas
#
# **Day 2 · 50 min** — demo 10 · guided 20 · independent 12 · wrap-up 3 (+ buffer)
#
# **You will:** use NumPy for fast maths on whole arrays, load and clean real monitoring data
# with pandas, answer ops questions with `groupby` and `merge` (tickets per site, MTTR), resample
# time series, and turn raw auth logs into one feature row per host.
#
# **Running project:** the per-host features you build here are exactly what the risk model in
# 2.2 learns from, and what the Ops Assistant (2.5, 2.7) scores every week.
#
# > Exercises marked ⭐ are stretch goals for faster participants. A green ✅ means your answer passed.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from labkit import DATA_DIR, OUTPUT_DIR, check

OUTPUT_DIR.mkdir(exist_ok=True)
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
print("numpy", np.__version__, "· pandas", pd.__version__)

# %% [markdown]
# ## 1. Demo: NumPy warm-up — maths on a whole array at once (instructor, 5 min)
#
# A Python list loops one element at a time. A NumPy **array** holds numbers of one type in a
# block of memory, and operations run on every element at once ("vectorised"). Below: 100,000
# five-minute utilisation samples (about a year of one link).

# %%
rng = np.random.default_rng(42)
util = rng.normal(55, 15, 100_000).clip(0, 100)     # fake samples, 0..100 %
print(type(util), util.shape, util.dtype, util[:5].round(1))

t0 = time.perf_counter()
busy_loop = 0
for u in util:                                      # the Python way: one by one
    if u > 80:
        busy_loop += 1
t_loop = time.perf_counter() - t0

t0 = time.perf_counter()
mask = util > 80                                    # boolean array: True where busy
busy_vec = mask.sum()                               # True counts as 1
t_vec = time.perf_counter() - t0

print(f"loop: {busy_loop} in {t_loop * 1000:.1f} ms   vectorised: {busy_vec} in {t_vec * 1000:.2f} ms")
print("mean", util.mean().round(1), "· p95", np.percentile(util, 95).round(1), "· max", util.max().round(1))
print("samples above 80% (first 3):", util[mask][:3].round(1))   # a mask also *selects*

# %% [markdown]
# ### Exercise 1 — capacity numbers without a loop
#
# Using only array operations (no `for`):
#
# - `pct_busy` — percentage of samples above 80 %;
# - `p99` — the 99th percentile;
# - `headroom_mbps` — for a 200 Mbit/s link, the spare capacity in Mbit/s at every sample
#   (an array the same shape as `util`).

# %%
### BEGIN SOLUTION
pct_busy = (util > 80).mean() * 100
p99 = np.percentile(util, 99)
headroom_mbps = (100 - util) / 100 * 200
### END SOLUTION

print(f"busy {pct_busy:.2f}% · p99 {p99:.1f}% · headroom min {headroom_mbps.min():.1f} Mbit/s")
check(abs(pct_busy - busy_loop / len(util) * 100) < 1e-9, "pct_busy matches the loop",
      hint="(util > 80).mean() is the fraction of True values")
check(90 < p99 < 100, "p99 in a plausible range", hint="np.percentile(util, 99)")
check(headroom_mbps.shape == util.shape and abs(headroom_mbps.max() - 200 * (100 - util.min()) / 100) < 1e-9,
      "headroom array", hint="(100 - util) / 100 * 200 works on the whole array")

# %% [markdown]
# ## 2. Demo: load and inspect real data with pandas (instructor, 5 min)
#
# pandas = NumPy columns with names, plus an index. A **DataFrame** is a table; each column is a
# **Series**. `parse_dates=` turns text timestamps into real datetimes (sortable, comparable,
# with `.dt.hour`, `.dt.dayofweek`...). The `Z` in our timestamps means UTC.

# %%
inv = pd.read_csv(DATA_DIR / "inventory" / "inventory.csv", parse_dates=["last_patched"])
tickets = pd.read_csv(DATA_DIR / "tickets" / "incidents.csv", parse_dates=["opened_at", "resolved_at"])
metrics = pd.read_csv(DATA_DIR / "metrics" / "interface_metrics.csv", parse_dates=["timestamp"])

print(inv.shape, tickets.shape, metrics.shape)      # (rows, columns)
metrics.head()

# %%
print(metrics.dtypes, "\n")
print(metrics.describe().round(1))                   # numeric summary per column

# %%
print(tickets["category"].value_counts(), "\n")     # counts per distinct value
print(tickets["priority"].value_counts(normalize=True).round(2))

# %% [markdown]
# ## 3. Guided exercises (20 min)
#
# ### Exercise 2 — inspect: what is in the data?
#
# Find, using pandas methods (no loops):
#
# - `n_links` — number of distinct `(hostname, interface)` pairs in `metrics`
#   (tip: `metrics[["hostname", "interface"]].drop_duplicates()`);
# - `nan_util` — how many `in_util_pct` values are missing (`.isna().sum()`);
# - `first_ts`, `last_ts` — first and last metric timestamps;
# - `top_category` — the most common ticket category.

# %%
### BEGIN SOLUTION
n_links = len(metrics[["hostname", "interface"]].drop_duplicates())
nan_util = int(metrics["in_util_pct"].isna().sum())
first_ts, last_ts = metrics["timestamp"].min(), metrics["timestamp"].max()
top_category = tickets["category"].value_counts().index[0]
### END SOLUTION

print(n_links, "links ·", nan_util, "missing values ·", first_ts, "->", last_ts, "· top:", top_category)
check(n_links == metrics["hostname"].nunique() and n_links > 20, "distinct links counted")
check(nan_util == metrics["in_util_pct"].isna().sum() and nan_util > 0, "missing utilisation values counted")
check(str(first_ts.date()) == "2026-09-21" and str(last_ts.date()) == "2026-10-18", "observation window",
      hint="use .min() and .max() on the timestamp column")
check(top_category == "network", "most common ticket category", hint="value_counts() sorts descending")

# %% [markdown]
# ### Exercise 3 — clean: find the collector gap and fill the NaNs
#
# Every link should report every 5 minutes. A monitoring collector failed for a while and those
# rows are simply **absent** (not NaN) — the most dangerous kind of missing data, because averages
# look fine. Detect it:
#
# 1. sort by `hostname`, `timestamp`; compute the time since the previous sample **per host**
#    with `groupby("hostname")["timestamp"].diff()`;
# 2. `gaps` = rows where that difference is larger than 5 minutes (keep `hostname`, `timestamp`
#    and the difference in a column called `gap`). The `timestamp` is when data came back.
#
# Then fill the isolated NaNs in `in_util_pct` by **linear interpolation within each host**
# (never interpolate across two different links!): `groupby(...)[col].transform(lambda s: s.interpolate())`.

# %%
metrics = metrics.sort_values(["hostname", "timestamp"]).reset_index(drop=True)
### BEGIN SOLUTION
metrics["gap"] = metrics.groupby("hostname")["timestamp"].diff()
gaps = metrics.loc[metrics["gap"] > pd.Timedelta("5min"), ["hostname", "timestamp", "gap"]]
metrics["in_util_pct"] = metrics.groupby("hostname")["in_util_pct"].transform(lambda s: s.interpolate())
### END SOLUTION

print(gaps)
samples_per_day = metrics.groupby(["hostname", metrics["timestamp"].dt.date]).size()
print("\nhost-days with fewer than 288 samples:\n", samples_per_day[samples_per_day < 288])

check(len(gaps) >= 1 and set(gaps["hostname"].str[:4]) == {"br05"}, "gap found, only at branch 05",
      hint="diff() per host, then keep rows where it is > pd.Timedelta('5min')")
check(gaps["timestamp"].dt.date.astype(str).eq("2026-10-07").all() and gaps["gap"].max() > pd.Timedelta("6h"),
      "gap on 2026-10-07, several hours long")
check(metrics["in_util_pct"].isna().sum() == 0, "no NaNs left in in_util_pct",
      hint="interpolate inside groupby('hostname')[...].transform(...)")

# %% [markdown]
# > **Ops lesson:** the gap must be reported, not silently filled. Seven hours of missing data
# > for a branch router is an incident in itself (was the collector down, or the WAN link?).

# %% [markdown]
# ## Demo: filter, group, aggregate (instructor, 4 min)
#
# Filtering uses boolean masks, exactly like NumPy. `groupby` = split rows into groups,
# apply a function to each, combine the results ("split-apply-combine", like `GROUP BY` in SQL).

# %%
wan = metrics[(metrics["link_type"] == "wan") & (metrics["timestamp"].dt.hour.between(8, 17))]
summary = (wan.groupby("hostname")
              .agg(samples=("in_util_pct", "size"),
                   mean_util=("in_util_pct", "mean"),
                   p95_util=("in_util_pct", lambda s: s.quantile(0.95)),
                   errors=("in_errors", "sum"))
              .sort_values("p95_util", ascending=False))
summary.round(1).head()

# %% [markdown]
# ### Exercise 4 — merge tickets with the inventory
#
# Tickets only carry a `hostname`. To ask "which **site** or **criticality** generates the most
# incidents?" join them to the inventory with `merge` (like a SQL join). Use
# `validate="many_to_one"`: it raises an error if the inventory had duplicate hostnames.
#
# - `tk` = tickets merged with `inv[["hostname", "site", "criticality", "role"]]` (left join);
# - `per_site` = number of tickets per site, sorted descending (a Series);
# - `per_crit` = number of tickets per criticality;
# - `mttr` = **median** time to resolve in hours per priority, `resolved_at - opened_at`
#   (`.dt.total_seconds() / 3600`). Open tickets have no `resolved_at` (NaT) and drop out of the median.

# %%
### BEGIN SOLUTION
tk = tickets.merge(inv[["hostname", "site", "criticality", "role"]], on="hostname", how="left",
                   validate="many_to_one")
per_site = tk["site"].value_counts()
per_crit = tk.groupby("criticality").size()
tk["ttr_h"] = (tk["resolved_at"] - tk["opened_at"]).dt.total_seconds() / 3600
mttr = tk.groupby("priority")["ttr_h"].median()
### END SOLUTION

print(per_site, "\n")
print(per_crit, "\n")
print("median hours to resolve:\n", mttr.round(1))
check(len(tk) == len(tickets) and tk["site"].notna().all(), "every ticket matched a device")
check(per_site.index[0] in ("dc1", "dc2") and per_site.sum() == len(tickets), "tickets per site",
      hint="tk['site'].value_counts()")
check(set(per_crit.index) == {"low", "medium", "high", "critical"}, "tickets per criticality")
check(list(mttr.index) == ["P1", "P2", "P3", "P4"] and mttr["P1"] < mttr["P3"] and 1 < mttr["P1"] < 24,
      "MTTR per priority: P1 fixed faster than P3", hint="subtract the two datetime columns, then .dt.total_seconds()")

# %% [markdown]
# ## Demo: time series — index by time, resample, rolling (instructor, 4 min)
#
# With timestamps as the **index**, pandas can `resample` (change the bucket size: 5 min → hour →
# day) and compute `rolling` windows (moving averages smooth out noise).

# %%
core = metrics[metrics["hostname"] == "dc1-core-01"].set_index("timestamp")["in_util_pct"]
hourly = core.resample("h").mean()                  # 5-minute samples -> hourly mean
daily_max = core.resample("D").max()
smooth = hourly.rolling(24).mean()                  # 24-hour moving average
print(hourly.head(3).round(1), "\n")
print(pd.DataFrame({"daily_max": daily_max, "24h_avg_at_midnight": smooth.resample("D").last()}).head().round(1))

# %% [markdown]
# ### Exercise 5 — is the Branch 03 WAN link running out of capacity?
#
# Branch 03 users complain about slowness. Runbook RB-003 says: *"Plot daily peak utilisation for
# the last 4 weeks. Fit a trend..."* (we fit the trend in 2.2).
#
# 1. `br03` = `in_util_pct` of `br03-rtr-01` (its WAN link `GigabitEthernet0/0/0`), indexed by timestamp;
# 2. `peak` = daily **maximum** (`resample("D").max()`), and `trend` = its 7-day rolling mean;
# 3. plot both on one chart with a dashed line at 80 % and save it to `OUTPUT_DIR / "br03_wan_peak.png"`.

# %%
### BEGIN SOLUTION
br03 = metrics[(metrics["hostname"] == "br03-rtr-01") & (metrics["interface"] == "GigabitEthernet0/0/0")]
br03 = br03.set_index("timestamp")["in_util_pct"]
peak = br03.resample("D").max()
trend = peak.rolling(7).mean()
### END SOLUTION

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(peak.index, peak, marker="o", label="daily peak")
ax.plot(trend.index, trend, linewidth=3, label="7-day rolling mean")
ax.axhline(80, linestyle="--", color="red", label="80 % (RB-003)")
ax.set(title="br03-rtr-01 WAN: daily peak utilisation", ylabel="%", ylim=(0, 105))
ax.legend(loc="lower right")
fig.autofmt_xdate()
fig.savefig(OUTPUT_DIR / "br03_wan_peak.png", dpi=100, bbox_inches="tight")
plt.show()

check(len(peak) == 28, "28 daily values", hint="resample('D').max() on a Series indexed by timestamp")
check(trend.iloc[-1] > trend.iloc[6] + 5, "the 7-day trend rises over the month")
check((OUTPUT_DIR / "br03_wan_peak.png").exists(), "chart saved")

# %% [markdown]
# Weekends dip (branches are closed), weekdays climb toward 100 %. A rolling mean over 7 days
# removes the weekly rhythm and shows the trend. Keep this series: 2.2 forecasts it.

# %% [markdown]
# ## 4. Independent exercise (12 min) — from raw auth logs to host features
#
# A model cannot read `auth.log`; it needs **one row per host with numbers**. The Day 1 parser
# gives us a list of dicts — one line turns it into a DataFrame. For the last lab week
# (**2026-10-12 00:00 UTC up to, not including, 2026-10-19**) build `feats`, indexed by hostname, with:
#
# | column | meaning |
# |---|---|
# | `failed_logins` | events whose `outcome` is not `"accepted"` |
# | `distinct_failed_src` | number of distinct `src_ip` among those failures |
# | `offhours_logins` | **accepted** logins before 07:00, from 19:00, or on Saturday/Sunday (`dayofweek >= 5`) |
#
# Every host in the inventory must appear (hosts with no events get 0: `reindex(..., fill_value=0)`).
# Then compare your columns with the toolkit's `build_host_features()` (the reference from 1.7),
# and save the comparison table as CSV.

# %%
from ops_toolkit.features import build_host_features
from ops_toolkit.parsers import parse_auth_log

events, stats = parse_auth_log()
auth = pd.DataFrame(events)
print(stats)
auth.head(3)

# %%
start, end = pd.Timestamp("2026-10-12", tz="UTC"), pd.Timestamp("2026-10-19", tz="UTC")
### BEGIN SOLUTION
week = auth[(auth["timestamp"] >= start) & (auth["timestamp"] < end)]
failed = week[week["outcome"] != "accepted"]
accepted = week[week["outcome"] == "accepted"]
hour, dow = accepted["timestamp"].dt.hour, accepted["timestamp"].dt.dayofweek
off = accepted[(hour < 7) | (hour >= 19) | (dow >= 5)]

feats = pd.DataFrame({
    "failed_logins": failed.groupby("hostname").size(),
    "distinct_failed_src": failed.groupby("hostname")["src_ip"].nunique(),
    "offhours_logins": off.groupby("hostname").size(),
}).reindex(inv["hostname"], fill_value=0).fillna(0).astype(int)
### END SOLUTION

feats.sort_values("failed_logins", ascending=False).head()

# %%
ref = build_host_features().set_index("hostname")     # same week by default (7 days before 2026-10-19)
cols = ["failed_logins", "distinct_failed_src", "offhours_logins"]
comparison = feats[cols].join(ref[cols], rsuffix="_ref")
mismatch = (feats[cols] != ref.loc[feats.index, cols]).any(axis=1)
print("hosts that differ from the reference:", int(mismatch.sum()))

out_csv = OUTPUT_DIR / "host_features_2026-10-12.csv"
comparison.to_csv(out_csv)
print("saved", out_csv.name, comparison.shape)

check(len(feats) == len(inv) and list(feats.columns[:3]) == cols, "one row per inventory host, three columns",
      hint="build a DataFrame from the three Series, then .reindex(inv['hostname'], fill_value=0)")
check(feats["failed_logins"].sum() > 1000 and feats["offhours_logins"].sum() > 100, "plausible totals")
check(mismatch.sum() == 0, "your features match build_host_features() exactly",
      hint="window is >= start and < end; off-hours = hour < 7 or hour >= 19 or weekend, accepted logins only")
check(out_csv.exists() and len(pd.read_csv(out_csv)) == len(inv), "feature CSV saved to OUTPUT_DIR")

# %% [markdown]
# `build_host_features()` adds firewall denies, interface errors, CPU, patch age, past tickets and
# config findings in the same way — 12 numeric features per host. That table is the input of 2.2.

# %% [markdown]
# ## ⭐ Stretch — when do the attacks happen?
#
# Build a **pivot table** of failed logins (all 4 weeks) with the hour of day as rows and the weekday
# (0 = Monday) as columns: `pd.pivot_table(..., index="hour", columns="weekday", values=..., aggfunc="count")`,
# missing combinations as 0. Show it as a heatmap with `plt.imshow` and find the busiest (hour, weekday).

# %%
### BEGIN SOLUTION
fails = auth[auth["outcome"] != "accepted"].assign(hour=lambda d: d["timestamp"].dt.hour,
                                                   weekday=lambda d: d["timestamp"].dt.dayofweek)
heat = pd.pivot_table(fails, index="hour", columns="weekday", values="src_ip", aggfunc="count", fill_value=0)
heat = heat.reindex(index=range(24), columns=range(7), fill_value=0)
### END SOLUTION

fig, ax = plt.subplots(figsize=(5, 6))
im = ax.imshow(heat, aspect="auto", cmap="viridis")
ax.set(xticks=range(7), xticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
       yticks=range(0, 24, 2), ylabel="hour (UTC)", title="Failed SSH logins")
fig.colorbar(im, ax=ax, label="count")
plt.show()

busiest = heat.stack().idxmax()
print("busiest (hour, weekday):", busiest, "with", heat.to_numpy().max(), "failures")
check(heat.shape == (24, 7) and heat.to_numpy().sum() == (auth["outcome"] != "accepted").sum(),
      "pivot covers every failed login")

# %% [markdown]
# ## Wrap-up
#
# - NumPy: vectorised maths and boolean masks replace loops — faster and shorter.
# - pandas: `read_csv(parse_dates=)` → inspect (`shape`, `dtypes`, `describe`, `value_counts`) →
#   clean (detect gaps, interpolate **per link**) → `groupby/agg` and `merge` answer ops questions.
# - Time series: `set_index` + `resample` + `rolling` turn 8,000 samples into a trend you can act on.
# - Feature engineering = raw events → one row of numbers per host. Models only see this table.
#
# **Next (2.2):** forecast when the Branch 03 link saturates, detect anomalies, and train the
# host-risk model on 26 weeks of these features.
