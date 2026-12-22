# %% [markdown]
# # 1.2 Data structures and control flow
#
# **Day 1 · 50 min** — demo 12 · guided 23 · independent 10 · wrap-up 5
#
# **You will:** hold a whole inventory in lists and dictionaries, compare collections with
# sets, and make decisions over many devices with loops, `if/elif` and comprehensions.
#
# **Running project:** the counting, filtering and "what is missing?" logic you write here
# becomes `inventory.py` in module 1.3 and the inventory part of the *Ops Toolkit* (1.7).
# On Day 2 the AI agent calls exactly these functions to answer questions like
# *"which critical devices are behind on patches?"*.
#
# > Exercises marked ⭐ are stretch goals for faster participants. Run cells with **Shift+Enter**.

# %% [markdown]
# ## 0. Load the inventory (1 min)
#
# The next cell reads `inventory.csv` with the `csv` module. You do not need the details
# yet (that is module 1.4): each row becomes a **dictionary** such as
# `{"hostname": "dc1-core-01", "site": "dc1", ...}`, and all rows go into a **list**.
# Note: every value is a **string**, even `"False"` and dates.

# %%
import csv
from datetime import date

from labkit import DATA_DIR, check

with open(DATA_DIR / "inventory" / "inventory.csv") as f:
    devices = list(csv.DictReader(f))      # list of dicts, one per CSV row

LAB_TODAY = date(2026, 10, 19)              # the lab's "now"
print(len(devices), "devices")
print(devices[0])

# %% [markdown]
# ## 1. Demo: lists (instructor, 3 min)
#
# A list is an **ordered** collection: index it, slice it, loop over it, append to it.

# %%
first = devices[0]
print(first["hostname"], "|", devices[-1]["hostname"])     # first and last element

hostnames = []
for d in devices[:5]:                       # slice: the first 5 elements
    hostnames.append(d["hostname"])
print(hostnames, len(hostnames))

print("dc1-core-01" in hostnames)           # membership test: scans the list
hostnames.sort(reverse=True)                # sorts IN PLACE, returns None
print(hostnames)

# %% [markdown]
# ## 2. Demo: dictionaries (instructor, 3 min)
#
# A dict maps **keys to values**. Lookup by key is instant, even with 100,000 entries.
# `d[key]` raises `KeyError` if the key is missing; `d.get(key, default)` does not.

# %%
dev = devices[0]
print(dev["mgmt_ip"], dev.get("rack", "no rack field"))

for key, value in list(dev.items())[:4]:   # .items() gives (key, value) pairs
    print(f"  {key:<10} = {value}")

# The counting pattern: you will use this all day
counts = {}
for d in devices:
    vendor = d["vendor"]
    counts[vendor] = counts.get(vendor, 0) + 1
print(counts)

# Index the inventory by hostname: one pass, then instant lookups
by_host = {d["hostname"]: d for d in devices}
print(by_host["br03-rtr-01"]["criticality"])

# %% [markdown]
# ## 3. Demo: comprehensions and sets (instructor, 3 min)
#
# A **comprehension** builds a list/dict/set in one line: `[expr for x in items if condition]`.
# A **set** holds unique values and supports maths: `a | b` (union), `a & b` (both),
# `a - b` (in a, not in b), `a ^ b` (in exactly one).

# %%
prod_firewalls = [d["hostname"] for d in devices if d["role"] == "firewall" and d["environment"] == "prod"]
print(prod_firewalls)

sites = {d["site"] for d in devices}         # set comprehension: duplicates vanish
print(sorted(sites))

ip_of = {d["hostname"]: d["mgmt_ip"] for d in devices if d["site"] == "br01"}   # dict comprehension
print(ip_of)

monitored = {"dc1-core-01", "dc1-core-02", "dc1-fw-01", "old-rtr-99"}
in_cmdb = set(by_host)                       # a dict's keys as a set
print("monitored but not in CMDB:", monitored - in_cmdb)
print("monitored and in CMDB:", monitored & in_cmdb)

# %% [markdown]
# ## 4. Demo: control flow, `enumerate`, `zip`, sorting (instructor, 3 min)
#
# - `if / elif / else`: the first true branch wins. `break` leaves a loop, `continue` skips to the next item.
# - `while` repeats until a condition is false (retries, polling).
# - `enumerate(items, start=1)` gives a counter; `zip(a, b)` walks two lists side by side.
# - `sorted(items, key=function)` sorts by whatever the function returns; `lambda d: ...` is a tiny inline function.

# %%
for i, d in enumerate(devices[:4], start=1):
    if d["criticality"] == "critical":
        label = "P1"
    elif d["criticality"] == "high":
        label = "P2"
    else:
        label = "P3"
    print(i, d["hostname"], label)

ports = [22, 443, 3389]
states = ["open", "open", "filtered"]
for port, state in zip(ports, states):
    print(f"tcp/{port}: {state}")

attempt = 1
while attempt <= 3:                          # e.g. retry a flaky check up to 3 times
    print("attempt", attempt)
    if attempt == 2:                         # pretend it succeeded on the 2nd try
        break
    attempt += 1

oldest = sorted(devices, key=lambda d: d["last_patched"])[:3]   # ISO dates sort correctly as text
print([(d["hostname"], d["last_patched"]) for d in oldest])

# %% [markdown]
# ## 5. Guided exercises (23 min)
#
# ### Exercise 1 — Count devices per role and per site (4 min)
#
# Build two dicts with the counting pattern from the demo: `per_role` (`{"server": 170, ...}`)
# and `per_site` (`{"dc1": 90, ...}`). Then print the roles **sorted by count, largest first**.

# %%
per_role = {}
per_site = {}
### BEGIN SOLUTION
for d in devices:
    per_role[d["role"]] = per_role.get(d["role"], 0) + 1
    per_site[d["site"]] = per_site.get(d["site"], 0) + 1
### END SOLUTION

for role, n in sorted(per_role.items(), key=lambda kv: kv[1], reverse=True):
    print(f"{role:<13} {n:>4}")

check(per_role.get("server") == 170 and per_role.get("core") == 4, "per_role counts")
check(per_site == {"dc1": 90, "dc2": 90, "br01": 10, "br02": 10, "br03": 10, "br04": 10, "br05": 10, "br06": 10},
      "per_site counts")
check(sum(per_role.values()) == len(devices), "every device counted exactly once")

# %% [markdown]
# The standard library already has this pattern built in, and you will meet it again in log parsing:

# %%
from collections import Counter

print(Counter(d["role"] for d in devices).most_common(3))

# %% [markdown]
# ### Exercise 2 — Critical devices not patched for 90+ days (5 min)
#
# Audit asks: *which `critical` devices have not been patched for 90 days or more?*
# Build `overdue`, a list of `(hostname, days)` tuples, **most overdue first**.
#
# Dates are text like `"2026-07-23"`; `date.fromisoformat(text)` turns them into a `date`,
# and subtracting two dates gives a `timedelta` whose `.days` is an `int`.

# %%
print((LAB_TODAY - date.fromisoformat("2026-07-23")).days, "days")   # how the maths works

overdue = []
### BEGIN SOLUTION
for d in devices:
    days = (LAB_TODAY - date.fromisoformat(d["last_patched"])).days
    if d["criticality"] == "critical" and days >= 90:
        overdue.append((d["hostname"], days))
overdue.sort(key=lambda t: t[1], reverse=True)
### END SOLUTION

for host, days in overdue:
    print(f"{host:<16} {days:>4} days")

check(len(overdue) == 13, f"{len(overdue)} critical devices overdue", hint="use >= 90, and only criticality == 'critical'")
check(overdue[0] == ("dc2-srv-db-39", 455), "sorted most overdue first", hint="sort by the second element, reverse=True")

# %% [markdown]
# ### Exercise 3 — Nested dict: site → role → count (4 min)
#
# Capacity planning wants a table per site. Build `layout` so that
# `layout["br01"] == {"access": 3, "firewall": 1, "router": 1, "server": 5}`.
#
# Tip: create the inner dict the first time you see a site: `layout.setdefault(site, {})`
# returns the inner dict (creating it if needed).

# %%
layout = {}
### BEGIN SOLUTION
for d in devices:
    roles = layout.setdefault(d["site"], {})
    roles[d["role"]] = roles.get(d["role"], 0) + 1
### END SOLUTION

for site in sorted(layout):
    print(site, dict(sorted(layout[site].items())))

check(layout.get("br01") == {"access": 3, "firewall": 1, "router": 1, "server": 5}, "br01 layout")
check(layout["dc2"]["loadbalancer"] == 2 and sum(layout["dc1"].values()) == 90, "dc layouts")

# %% [markdown]
# ### Exercise 4 — Which network devices have no config backup? (5 min)
#
# `data/configs/` holds one `<hostname>.cfg` per backed-up device. The cell below gives you the
# set of hostnames that have a backup (`Path.glob` and `.stem` come in 1.4).
#
# 1. `network` = set of hostnames whose role is one of `NETWORK_ROLES`.
# 2. `no_backup` = network devices **without** a config file.
# 3. `orphans` = config files that belong to **no device** in the inventory (decommissioned kit?).
# 4. `missing_roles` = the set of roles among `no_backup`: which kinds of device does the backup job skip?

# %%
NETWORK_ROLES = {"core", "dist", "access", "router", "firewall", "loadbalancer"}
backed_up = {p.stem for p in (DATA_DIR / "configs").glob("*.cfg")}
print(len(backed_up), "config files, e.g.", sorted(backed_up)[:3])

# 1. hostnames of all network devices (a set comprehension)
network = set()
### BEGIN SOLUTION
network = {d["hostname"] for d in devices if d["role"] in NETWORK_ROLES}
### END SOLUTION
# 2. network devices without a config file
no_backup = set()
### BEGIN SOLUTION
no_backup = network - backed_up
### END SOLUTION
# 3. config files with no device in the inventory
orphans = set()
### BEGIN SOLUTION
orphans = backed_up - {d["hostname"] for d in devices}
### END SOLUTION
# 4. roles of the devices in no_backup (look each one up in by_host)
missing_roles = set()
### BEGIN SOLUTION
missing_roles = {by_host[h]["role"] for h in no_backup}
### END SOLUTION

print(len(network), "network devices;", len(no_backup), "without backup:", sorted(no_backup))
print("orphan configs:", orphans or "none")
print("roles the backup job skips:", missing_roles)

check(len(network) == 70, "70 network devices")
check(len(no_backup) == 14 and "dc1-fw-01" in no_backup, "devices without backup",
      hint="set difference: network - backed_up")
check(orphans == set(), "no orphan configs (an empty set is a valid answer!)",
      hint="compare backed_up with ALL inventory hostnames, not only network ones")
check(missing_roles == {"firewall", "loadbalancer"}, "the backup job skips firewalls and load balancers")

# %% [markdown]
# ### Exercise 5 — Diff two config snapshots with sets (5 min)
#
# A config is a list of lines, so "what changed?" is set maths. We take the real
# `br01-acc-01.cfg` as the **before** snapshot and build an **after** snapshot in code,
# as if a colleague had hardened the VTY lines and changed the syslog server.
#
# Compute `removed` (lines only in before) and `added` (lines only in after) as **sets**.
# Then print them sorted, prefixed with `-` and `+` like a `diff`.

# %%
before = (DATA_DIR / "configs" / "br01-acc-01.cfg").read_text().splitlines()

after = []
for line in before:
    if line == " transport input telnet ssh":
        after.append(" transport input ssh")                  # changed line
    elif line == "logging host 10.10.0.20":
        after.append("logging host 10.20.0.20")               # changed line
    elif line.startswith(" duplex half"):
        continue                                              # line deleted
    else:
        after.append(line)
after.insert(after.index("ip ssh version 2") + 1, "ip ssh time-out 60")   # line added

removed = set()
added = set()
### BEGIN SOLUTION
removed = set(before) - set(after)
added = set(after) - set(before)
### END SOLUTION

for line in sorted(removed):
    print("-", line)
for line in sorted(added):
    print("+", line)

check(removed == {" transport input telnet ssh", "logging host 10.10.0.20", " duplex half"}, "removed lines")
check(added == {" transport input ssh", "logging host 10.20.0.20", "ip ssh time-out 60"}, "added lines")

# %% [markdown]
# **Caveat for real life:** a set forgets order and duplicates. `" shutdown"` appears under many
# interfaces, so deleting one of them would be invisible here. For change reviews use
# `difflib.unified_diff(before, after)`, which keeps context. Sets are perfect for
# "is this required line present?" questions, which is exactly what config audits ask (1.4).

# %%
import difflib

print("\n".join(difflib.unified_diff(before, after, "before", "after", lineterm="", n=1)))

# %% [markdown]
# ## 6. Independent exercise (10 min) — a patch & backup action list
#
# Build `actions`: a list of dicts `{"hostname": ..., "action": ...}` with **one entry per
# network device** (role in `NETWORK_ROLES`). Apply these rules **in this order**; the
# first rule that matches wins (that is what `if / elif / else` does):
#
# | # | rule | action |
# |---|---|---|
# | 1 | criticality is `critical` and patch age ≥ 90 days | `PATCH-NOW` |
# | 2 | patch age ≥ 365 days | `PATCH-OVERDUE` |
# | 3 | no config backup (not in `backed_up`) | `ADD-BACKUP` |
# | 4 | `os_version` is `IOS-XE 17.6.3` (vendor end-of-support) | `PLAN-UPGRADE` |
# | 5 | patch age ≥ 180 days | `PATCH-NEXT-WINDOW` |
# | 6 | anything else | `OK` |
#
# Then build `summary` = a dict counting devices per action, and print the non-OK actions
# sorted by hostname.

# %%
actions = []
### BEGIN SOLUTION
for d in devices:
    if d["role"] not in NETWORK_ROLES:
        continue
    age = (LAB_TODAY - date.fromisoformat(d["last_patched"])).days
    if d["criticality"] == "critical" and age >= 90:
        action = "PATCH-NOW"
    elif age >= 365:
        action = "PATCH-OVERDUE"
    elif d["hostname"] not in backed_up:
        action = "ADD-BACKUP"
    elif d["os_version"] == "IOS-XE 17.6.3":
        action = "PLAN-UPGRADE"
    elif age >= 180:
        action = "PATCH-NEXT-WINDOW"
    else:
        action = "OK"
    actions.append({"hostname": d["hostname"], "action": action})
### END SOLUTION

summary = {}
### BEGIN SOLUTION
for a in actions:
    summary[a["action"]] = summary.get(a["action"], 0) + 1
for a in sorted(actions, key=lambda a: a["hostname"]):
    if a["action"] != "OK":
        print(f"{a['hostname']:<14} {a['action']}")
### END SOLUTION

print(summary)
check(len(actions) == 70, "one action per network device")
check(summary == {"OK": 30, "PLAN-UPGRADE": 18, "ADD-BACKUP": 12, "PATCH-OVERDUE": 4,
                  "PATCH-NOW": 4, "PATCH-NEXT-WINDOW": 2}, "action counts",
      hint="order matters: an old critical device is PATCH-NOW, not PATCH-OVERDUE")
check({"hostname": "br04-rtr-01", "action": "PATCH-NOW"} in actions, "br04-rtr-01 must be patched now")

# %% [markdown]
# ## ⭐ Stretch — maintenance batches with `while`
#
# The change board allows at most **4 devices per maintenance window**, and never **two
# devices from the same site** in one window (keep a redundant path up).
#
# Take every network device whose patch age is ≥ 90 days, order them most urgent first
# (criticality `critical` > `high` > `medium` > `low`, then oldest patch first), and fill
# windows greedily: `while` devices remain, start a new batch, walk the remaining list and
# add each device that still fits. Store the result in `batches` (a list of lists of hostnames).
#
# Hint: `RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}` and a sort key returning a
# tuple, e.g. `(-RANK[...], d["last_patched"])`.

# %%
RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}

batches = []
### BEGIN SOLUTION
todo = [d for d in devices if d["role"] in NETWORK_ROLES
        and (LAB_TODAY - date.fromisoformat(d["last_patched"])).days >= 90]
todo.sort(key=lambda d: (-RANK[d["criticality"]], d["last_patched"]))
while todo:
    batch, sites_used = [], set()
    for d in list(todo):                   # iterate over a copy: we remove from todo
        if len(batch) < 4 and d["site"] not in sites_used:
            batch.append(d["hostname"])
            sites_used.add(d["site"])
            todo.remove(d)
    batches.append(batch)
### END SOLUTION

for n, batch in enumerate(batches, start=1):
    print(f"window {n}: {batch}")

flat = [h for b in batches for h in b]
check(all(len(b) <= 4 for b in batches) and batches, "max 4 devices per window")
check(all(len({by_host[h]["site"] for h in b}) == len(b) for b in batches), "never two devices from one site")
check(len(flat) == len(set(flat)) == 16, "every overdue network device scheduled exactly once")
check(batches[0][0] == "br04-rtr-01", "most urgent device goes first")

# %% [markdown]
# ## Wrap-up
#
# - **list** = ordered rows; **dict** = lookup by key (counting, indexing by hostname); **set** = uniqueness and "what is missing?".
# - Comprehensions build collections in one readable line; `sorted(..., key=...)` sorts by anything.
# - `if / elif / else` encodes runbook rules; the **order** of the rules is part of the policy.
# - Sets answer "which devices lack X?" in one line; real change review needs `difflib` too.
#
# **Next (1.3):** we wrap this logic into reusable, documented **functions** and our own module,
# and test it with `pytest`.
