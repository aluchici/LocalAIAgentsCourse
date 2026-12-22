# %% [markdown]
# # 1.4 Files, formats and log parsing
#
# **Day 1 · 60 min** — demo 12 · guided 28 · independent 12 · wrap-up 3
#
# **You will:** read and write files safely with `pathlib` and `with open()`, convert between
# CSV, JSON and YAML, clean a messy CMDB export, and parse syslog and firewall logs with
# **regular expressions** that never crash on a bad line.
#
# **Running project:** these parsers become `ops_toolkit.parsers` (1.7). On Day 2 the agent calls
# them to answer *"who is brute-forcing our jump hosts?"*, and pandas/scikit-learn (2.1, 2.2) start
# from the clean data you produce here.
#
# > Exercises marked ⭐ are stretch goals for faster participants. Run cells with **Shift+Enter**.

# %%
import csv
import json
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import yaml

from labkit import DATA_DIR, OUTPUT_DIR, check

OUTPUT_DIR.mkdir(exist_ok=True)
print("read from :", DATA_DIR)
print("write to  :", OUTPUT_DIR, "(never write into data/)")

# %% [markdown]
# ## 1. Demo: paths and files (instructor, 3 min)
#
# - `Path` objects join with `/`, work on Linux and Windows, and know `.name`, `.stem`, `.suffix`, `.exists()`.
# - `with open(path) as f:` closes the file even if an error happens. Iterating over `f` reads
#   **one line at a time**, so a 10 GB log never has to fit in memory.
# - `errors="replace"` keeps going if a log contains a byte that is not valid UTF-8.

# %%
log_path = DATA_DIR / "logs" / "auth.log"
print(log_path.name, log_path.suffix, log_path.exists(), f"{log_path.stat().st_size / 1e6:.1f} MB")

with open(log_path, errors="replace") as f:
    for n, line in enumerate(f, start=1):
        print(repr(line))              # note the trailing '\n' on every line
        if n == 3:
            break

configs = sorted((DATA_DIR / "configs").glob("*.cfg"))
print(len(configs), "configs, first:", configs[0].name, "stem:", configs[0].stem)

# %% [markdown]
# ## 2. Demo: CSV, JSON and YAML (instructor, 4 min)
#
# | format | read | write | note |
# |---|---|---|---|
# | CSV | `csv.DictReader(f)` | `csv.DictWriter(f, fieldnames)` | every value is a **string**; open with `newline=""` |
# | JSON | `json.load(f)` | `json.dump(obj, f, indent=2)` | APIs speak it; has real `true/false`, numbers, `null` |
# | YAML | `yaml.safe_load(f)` | `yaml.safe_dump(obj, f)` | humans write it (Ansible, policies) |
#
# **Never `yaml.load()` on input you did not write.** Full YAML can construct arbitrary Python objects
# (tags like `!!python/object/apply:os.system`), so a crafted file runs code on your server.
# `safe_load` only builds plain dicts, lists, strings and numbers.

# %%
with open(DATA_DIR / "inventory" / "inventory.csv", newline="") as f:
    rows = list(csv.DictReader(f))
print("CSV :", rows[0]["hostname"], repr(rows[0]["pci_scope"]))           # 'False' is a string!

data = json.loads((DATA_DIR / "inventory" / "inventory.json").read_text())
print("JSON:", data[0]["hostname"], repr(data[0]["pci_scope"]))           # a real bool

doc = yaml.safe_load((DATA_DIR / "inventory" / "inventory.yaml").read_text())
print("YAML:", list(doc["sites"]), doc["sites"]["br01"]["mgmt_subnet"])   # nested by site

evil = "!!python/object/apply:os.system ['echo PWNED']"
try:
    yaml.safe_load(evil)
except yaml.YAMLError as e:
    print("safe_load refused it:", type(e).__name__)

# %% [markdown]
# ## 3. Guided exercises, part 1 (10 min)
#
# ### Exercise 1 — CSV → JSON → YAML (5 min)
#
# The branch team wants the **br01** devices as JSON (for an API) and YAML (for Ansible).
#
# 1. From `rows`, keep the br01 devices and keep only the fields in `FIELDS`.
# 2. Fix the types on the way: `pci_scope` must become a real `bool` (`"True"` → `True`).
# 3. Write them to `OUTPUT_DIR / "br01.json"` (`json.dump(..., indent=2)`) and
#    `OUTPUT_DIR / "br01.yaml"` (`yaml.safe_dump(..., sort_keys=False)`).
# 4. Read **both** files back into `from_json` and `from_yaml`.

# %%
FIELDS = ["hostname", "mgmt_ip", "role", "criticality", "pci_scope", "last_patched"]

br01 = []
### BEGIN SOLUTION
for r in rows:
    if r["site"] == "br01":
        d = {k: r[k] for k in FIELDS}
        d["pci_scope"] = d["pci_scope"] == "True"
        br01.append(d)

with open(OUTPUT_DIR / "br01.json", "w") as f:
    json.dump(br01, f, indent=2)
with open(OUTPUT_DIR / "br01.yaml", "w") as f:
    yaml.safe_dump(br01, f, sort_keys=False)
### END SOLUTION

from_json = from_yaml = None
### BEGIN SOLUTION
from_json = json.loads((OUTPUT_DIR / "br01.json").read_text())
from_yaml = yaml.safe_load((OUTPUT_DIR / "br01.yaml").read_text())
### END SOLUTION

if (OUTPUT_DIR / "br01.yaml").exists():
    print((OUTPUT_DIR / "br01.yaml").read_text()[:200])
check(len(br01) == 10 and list(br01[0]) == FIELDS, "10 br01 devices with the chosen fields")
check(all(isinstance(d["pci_scope"], bool) for d in br01), "pci_scope is a real bool",
      hint="compare the string: r['pci_scope'] == 'True'")
check(from_json == br01 and from_yaml == br01, "both files read back identical")

# %% [markdown]
# ## 4. Demo: regular expressions (instructor, 5 min)
#
# A regex describes the *shape* of text. The handful you need for logs:
#
# | piece | means | piece | means |
# |---|---|---|---|
# | `\d` `\w` `\s` `\S` | digit, word char, whitespace, non-space | `+` `*` `?` `{2}` | 1+, 0+, optional, exactly 2 |
# | `^` `$` | start, end of line | `(...)` | capture group |
# | `(?P<name>...)` | **named** group | `a\|b` | either |
#
# Always write patterns as raw strings `r"..."` so `\d` reaches the regex engine untouched.
# `re.compile` once, then use `.match` (at the start), `.search` (anywhere) or `.findall` (all hits).

# %%
line = "Oct  3 14:02:11 dc1-srv-jump-12 sshd[2211]: Failed password for root from 203.0.113.7 port 51022 ssh2"

IP_RE = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}")         # (?:...) groups without capturing
print(IP_RE.search(line).group())                       # first match anywhere

FAIL_RE = re.compile(r"Failed password for (\S+) from (\S+) port (\d+)")
m = FAIL_RE.search(line)
print(m.group(1), m.group(2), int(m.group(3)))          # numbered groups

FAIL_RE = re.compile(r"Failed password for (?P<user>\S+) from (?P<ip>\S+) port (?P<port>\d+)")
m = FAIL_RE.search(line)
print(m["user"], m.groupdict())                         # named groups: readable and robust

print(FAIL_RE.search("Accepted publickey for svc_monitor from 10.10.0.41 port 45813 ssh2"))  # None: no match

cfg_line = "ntp server 10.10.0.5 prefer   ntp server 10.20.0.5"
print(IP_RE.findall(cfg_line))                          # every match, as a list

# key=value pairs (firewall logs): findall with two groups gives (key, value) tuples -> dict
kv = "action=deny src=192.0.2.144 dst=10.20.0.77 proto=tcp dport=3389"
print(dict(re.findall(r"(\w+)=(\S+)", kv)))

# %% [markdown]
# ### Exercise 2 — Parse the firewall log, skipping bad lines (5 min)
#
# Each good line is `<ISO timestamp>Z <firewall> key=value key=value ...`. About 70,000 lines;
# some are malformed (a `SYSTEM:` line, missing `src`/`dst`, `dport=?443`).
#
# Complete `parse_fw_line(line)`: return a dict with `timestamp`, `firewall` and all key/value pairs
# (with `dport` as an `int`), or `None` if the line does not match `FW_HEAD`, any of `REQUIRED` is
# missing, or `dport` is not all digits (`str.isdigit()`). The loop that counts is given.

# %%
FW_HEAD = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z\s+(?P<fw>\S+)\s+(?P<rest>.*)$")
KV = re.compile(r"(\w+)=(\S+)")
REQUIRED = ("action", "src", "dst", "dport")


def parse_fw_line(line: str) -> dict | None:
    """Parse one firewall log line into a dict, or None if it is malformed."""
    ### BEGIN SOLUTION
    m = FW_HEAD.match(line.strip())
    if not m:
        return None
    fields = dict(KV.findall(m["rest"]))
    if any(k not in fields for k in REQUIRED) or not fields["dport"].isdigit():
        return None
    fields["dport"] = int(fields["dport"])
    return {"timestamp": m["ts"], "firewall": m["fw"], **fields}
    ### END SOLUTION


fw_events, fw_stats = [], Counter()
with open(DATA_DIR / "logs" / "firewall.log", errors="replace") as f:
    for line in f:
        if not line.strip():
            continue
        ev = parse_fw_line(line)
        if ev:
            fw_events.append(ev)
            fw_stats["parsed"] += 1
        else:
            fw_stats["skipped"] += 1

print(dict(fw_stats))
denied = Counter(e["dport"] for e in fw_events if e["action"] == "deny")
print("most denied ports:", denied.most_common(5))
check(fw_stats == {"parsed": 69949, "skipped": 66}, "69,949 parsed, 66 malformed lines skipped",
      hint="dport=?443 must be rejected: check fields['dport'].isdigit()")
check(isinstance(fw_events[0]["dport"], int) and fw_events[0]["firewall"] == "br04-fw-01", "fields typed")

# %% [markdown]
# ## 5. Guided exercises, part 2 (18 min)
#
# ### Exercise 3 — Parse `auth.log` (6 min)
#
# sshd lines look like `Sep 21 00:41:04 host sshd[1359]: <message>`. Two traps:
# - **syslog has no year**: we must supply it (the lab data is from 2026);
# - the file has blank lines, **truncated** lines and non-sshd noise: count them, never crash.
#
# The pattern is given, written with `re.VERBOSE` so it can span lines with comments
# (spaces must then be written as `\ `). Complete `parse_auth_line` and the counting loop.
# `outcome` is `"accepted"`, `"failed"` or `"invalid_user"`, depending on which user group matched.

# %%
AUTH_RE = re.compile(r"""
    ^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\ \d{2}:\d{2}:\d{2})\     # 'Sep 21 00:41:04' or 'Oct  1 ...'
    (?P<host>\S+)\ sshd\[\d+\]:\                            # host and process
    (?: Accepted\ \w+\ for\ (?P<ok_user>\S+)                # Accepted password|publickey for X
      | Failed\ password\ for\ (?:invalid\ user\ )?(?P<bad_user>\S+)
      | Invalid\ user\ (?P<inv_user>\S+) )
    \ from\ (?P<ip>\d{1,3}(?:\.\d{1,3}){3})\ port\ (?P<port>\d+)
""", re.VERBOSE)


def parse_auth_line(line: str, year: int = 2026) -> dict | None:
    """Parse one sshd login line into a dict, or None if it is not a login event.

    Keys: timestamp (datetime), hostname, outcome, user, src_ip, port (int).
    """
    m = AUTH_RE.match(line)
    if not m:
        return None
    ### BEGIN SOLUTION
    if m["ok_user"]:
        outcome, user = "accepted", m["ok_user"]
    elif m["bad_user"]:
        outcome, user = "failed", m["bad_user"]
    else:
        outcome, user = "invalid_user", m["inv_user"]
    ts = datetime.strptime(f"{year} {m['ts']}", "%Y %b %d %H:%M:%S")
    return {"timestamp": ts, "hostname": m["host"], "outcome": outcome, "user": user,
            "src_ip": m["ip"], "port": int(m["port"])}
    ### END SOLUTION


print(parse_auth_line("Oct  1 00:21:04 dc2-srv-app-04 sshd[4801]: Accepted password for a.popescu from 10.10.0.45 port 42555 ssh2"))

events, stats = [], Counter()      # stats keys: "parsed", "skipped", "blank"
### BEGIN SOLUTION
with open(DATA_DIR / "logs" / "auth.log", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n")
        if not line.strip():
            stats["blank"] += 1
            continue
        ev = parse_auth_line(line)
        if ev:
            events.append(ev)
            stats["parsed"] += 1
        else:
            stats["skipped"] += 1
### END SOLUTION

print(dict(stats), Counter(e["outcome"] for e in events))
check(stats == {"parsed": 12265, "skipped": 4226, "blank": 10}, "every line accounted for",
      hint="strip the newline, count blank lines first, then parse or count as skipped")
check(events[0]["timestamp"] == datetime(2026, 9, 21, 0, 1, 6) and events[0]["outcome"] == "invalid_user",
      "year supplied, outcome detected", hint='strptime(f"{year} {m[\'ts\']}", "%Y %b %d %H:%M:%S")')
check(Counter(e["outcome"] for e in events)["accepted"] == 5448, "5,448 accepted logins")

# %% [markdown]
# ### Exercise 4 — Clean the messy CMDB export (7 min)
#
# `inventory_messy.csv` is what a real CMDB export looks like. Look at it first:

# %%
messy_path = DATA_DIR / "inventory" / "inventory_messy.csv"
for ln in messy_path.read_text().splitlines()[:8] + ["..."] + messy_path.read_text().splitlines()[-2:]:
    print(ln[:110])

# %% [markdown]
# Write `clean_row(row)` returning `(clean_dict, None)` or `(None, "reason")`. Rules:
#
# | field | rule |
# |---|---|
# | all | strip whitespace from every value |
# | `hostname` | lower-case |
# | `mgmt_ip` | must be a valid IP (`ipaddress`) **inside** `mgmt_subnet`, else reject with a reason |
# | `pci_scope` | `True/yes/Y/1` → `True`, anything else → `False` (use `to_bool`) |
# | `criticality` | lower-case; empty → `"medium"` (CMDB default) |
# | `last_patched` | `YYYY-MM-DD` or `DD/MM/YYYY` → ISO text `YYYY-MM-DD`; empty stays `""` (use `to_iso_date`) |
#
# The loop (given) skips the comment line and the `TOTAL` row, and rejects duplicate hostnames
# (first one wins). Then write `clean` and `rejected` to CSV with `DictWriter`.

# %%
import ipaddress


def to_bool(text: str) -> bool:
    """CMDB yes/no in any spelling -> bool."""
    return text.strip().lower() in ("true", "yes", "y", "1")


def to_iso_date(text: str) -> str:
    """'2026-10-09' or '09/10/2026' (day first) -> '2026-10-09'; '' stays ''. Raises ValueError otherwise."""
    if not text:
        return ""
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"unknown date format {text!r}")


def clean_row(row: dict) -> tuple[dict | None, str | None]:
    """Normalise one CMDB row. Returns (clean_row, None) or (None, reason_for_rejection)."""
    r = {k.strip(): (v or "").strip() for k, v in row.items()}
    ### BEGIN SOLUTION
    r["hostname"] = r["hostname"].lower()
    try:
        ip = ipaddress.ip_address(r["mgmt_ip"])
    except ValueError:
        return None, f"invalid mgmt_ip {r['mgmt_ip']!r}"
    if ip not in ipaddress.ip_network(r["mgmt_subnet"], strict=False):
        return None, f"mgmt_ip {ip} outside {r['mgmt_subnet']}"
    r["pci_scope"] = to_bool(r["pci_scope"])
    r["criticality"] = r["criticality"].lower() or "medium"
    r["last_patched"] = to_iso_date(r["last_patched"])
    ### END SOLUTION
    return r, None


clean, rejected, seen = [], [], set()
with open(messy_path, newline="") as f:
    lines = [ln for ln in f if not ln.startswith("#")]          # drop the comment line
for line_no, row in enumerate(csv.DictReader(lines), start=3):  # file line numbers (comment + header first)
    if row["hostname"].strip() == "TOTAL":
        continue
    good, reason = clean_row(row)
    if good and good["hostname"] in seen:
        good, reason = None, "duplicate hostname"
    if good:
        seen.add(good["hostname"])
        clean.append(good)
    else:
        rejected.append({"line": line_no, "hostname": row["hostname"].strip(), "reason": reason})

### BEGIN SOLUTION
with open(OUTPUT_DIR / "inventory_clean.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(clean[0]))
    w.writeheader()
    w.writerows(clean)
with open(OUTPUT_DIR / "inventory_rejected.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["line", "hostname", "reason"])
    w.writeheader()
    w.writerows(rejected)
### END SOLUTION

for r in rejected:
    print(r)
check(len(clean) == 57 and len(rejected) == 5, f"{len(clean)} clean rows, {len(rejected)} rejected")
check({r["hostname"] for r in rejected} == {"dc2-srv-mq-63", "BR03-SRV-APP-02", "dc1-fw-02", "dc2-rtr-02", "dc1-acc-04"},
      "the right rows rejected", hint="BR03-SRV-APP-02 has an IP from the wrong subnet")
by_host = {r["hostname"]: r for r in clean}
check(by_host["dc1-srv-db-05"]["last_patched"] == "2026-09-10" and by_host["dc1-srv-batch-67"]["pci_scope"] is True
      and by_host["dc1-srv-jump-11"]["criticality"] == "medium", "dates, booleans and defaults normalised",
      hint="'10/09/2026' is day-first: 10 September")
check(len(list(csv.DictReader(open(OUTPUT_DIR / "inventory_clean.csv")))) == 57
      and (OUTPUT_DIR / "inventory_rejected.csv").exists(), "both CSV files written")

# %% [markdown]
# ### Exercise 5 — Audit a config against the baseline policy (5 min)
#
# `baseline_policy.yaml` lists `required` patterns (must appear on some line) and `forbidden` ones
# (must appear on no line). One trap first: some configs were saved on Windows (**CRLF** line ends).

# %%
policy = yaml.safe_load((DATA_DIR / "configs" / "baseline_policy.yaml").read_text())
print([r["id"] for r in policy["required"]], [r["id"] for r in policy["forbidden"]])

raw = (DATA_DIR / "configs" / "br01-acc-02.cfg").read_bytes()
print(raw[:40])                                       # b'...\r\n': Windows line endings
print("ip ssh version 2\r" == "ip ssh version 2")      # False: a stray \r breaks comparisons and set diffs
print(repr(raw.decode().splitlines()[1]))             # splitlines() handles \n and \r\n
# (text mode `open()`/`read_text()` also converts \r\n to \n; `newline=""` and raw bytes from SSH do not)

# %% [markdown]
# Complete `audit_config(text, policy)`: return a list of findings
# `{"rule_id": ..., "kind": "missing" | "forbidden", "line": <offending line or "">}`.
# Use `text.splitlines()`, compile each pattern, and `re.search` it on each line (strip forbidden-check lines).

# %%
def audit_config(text: str, policy: dict) -> list[dict]:
    """Check one device config against the baseline policy and return its findings."""
    lines = text.splitlines()
    findings = []
    ### BEGIN SOLUTION
    for rule in policy["required"]:
        rx = re.compile(rule["pattern"])
        if not any(rx.search(ln) for ln in lines):
            findings.append({"rule_id": rule["id"], "kind": "missing", "line": ""})
    for rule in policy["forbidden"]:
        rx = re.compile(rule["pattern"])
        for ln in lines:
            if rx.search(ln.strip()):
                findings.append({"rule_id": rule["id"], "kind": "forbidden", "line": ln.strip()})
    ### END SOLUTION
    return findings


f1 = audit_config((DATA_DIR / "configs" / "br01-acc-01.cfg").read_text(), policy)
for f in f1:
    print(f)
check(sorted(f["rule_id"] for f in f1) == ["SSH-ONLY", "TELNET"], "br01-acc-01: telnet on VTY")
check(audit_config((DATA_DIR / "configs" / "br01-acc-02.cfg").read_bytes().decode(), policy) == [],
      "a clean CRLF config has no findings")
check({f["rule_id"] for f in audit_config((DATA_DIR / "configs" / "dc1-core-02.cfg").read_text(), policy)}
      == {"PWD-ENC", "NTP", "ENABLE-PLAIN"}, "dc1-core-02: three findings")

# %% [markdown]
# ## 6. Independent exercise (12 min) — brute-force report
#
# Using `events` from Exercise 3 (failures = outcome `failed` **or** `invalid_user`):
#
# 1. `top_sources`: the 5 source IPs with the most failures, as `(ip, count)` (`Counter.most_common`).
# 2. `compromised`: every `(src_ip, hostname)` pair where an **accepted** login came **after at least
#    50 failures** from the same source to the same host. Walk the events in time order and keep a
#    failure `Counter` per pair. Store a dict per hit:
#    `{"src_ip", "hostname", "failures_before", "accepted_at", "user"}` (first success only, ISO time text).
# 3. Save `compromised` to `OUTPUT_DIR / "brute_force.json"`: this is what goes into the incident ticket.
#
# Runbook RB-001 says: a success after a burst is a **probable compromise**; escalate, do not just block.

# %%
top_sources = []
compromised = []
### BEGIN SOLUTION
fails = Counter(e["src_ip"] for e in events if e["outcome"] != "accepted")
top_sources = fails.most_common(5)

per_pair = Counter()
already = set()
for e in sorted(events, key=lambda e: e["timestamp"]):
    pair = (e["src_ip"], e["hostname"])
    if e["outcome"] != "accepted":
        per_pair[pair] += 1
    elif per_pair[pair] >= 50 and pair not in already:
        already.add(pair)
        compromised.append({"src_ip": pair[0], "hostname": pair[1], "failures_before": per_pair[pair],
                            "accepted_at": e["timestamp"].isoformat(), "user": e["user"]})

with open(OUTPUT_DIR / "brute_force.json", "w") as f:
    json.dump(compromised, f, indent=2)
### END SOLUTION

print("top sources:", top_sources)
for c in compromised:
    print(c)

check(top_sources[:1] == [("203.0.113.193", 208)] and len(top_sources) == 5, "top 5 failure sources")
check(len(compromised) == 6 and all(c["failures_before"] >= 50 for c in compromised), "6 probable compromises")
check(json.loads((OUTPUT_DIR / "brute_force.json").read_text()) == compromised, "report saved as JSON")

# %% [markdown]
# Cross-check against the reference implementation in `ops_toolkit` (you will build your own version
# of it in 1.7). Its `later_success` flag is simpler (any success at all), so agreeing here is a
# useful sanity check, not a proof.

# %%
from ops_toolkit.parsers import brute_force_suspects, parse_auth_log

ref_events, ref_stats = parse_auth_log()
ref = {(s["src_ip"], s["hostname"]) for s in brute_force_suspects(ref_events, threshold=50) if s["later_success"]}
mine = {(c["src_ip"], c["hostname"]) for c in compromised}
print("reference stats:", ref_stats)
check(mine == ref, "your compromised pairs match ops_toolkit.parsers.brute_force_suspects")

# %% [markdown]
# ## ⭐ Stretch — audit every config → findings CSV
#
# Run `audit_config` over **all** `*.cfg` files, add the `hostname` (from the file name) to each finding,
# and write `OUTPUT_DIR / "config_findings.csv"` with columns `hostname, rule_id, kind, line`.
# Then print the number of findings per rule and the 5 worst devices. Which rule would you fix first,
# and why is `TELNET` always paired with `SSH-ONLY`?

# %%
all_findings = []
### BEGIN SOLUTION
for cfg in sorted((DATA_DIR / "configs").glob("*.cfg")):
    for f in audit_config(cfg.read_text(errors="replace"), policy):
        all_findings.append({"hostname": cfg.stem, **f})

with open(OUTPUT_DIR / "config_findings.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["hostname", "rule_id", "kind", "line"])
    w.writeheader()
    w.writerows(all_findings)

print(Counter(f["rule_id"] for f in all_findings).most_common())
print(Counter(f["hostname"] for f in all_findings).most_common(5))
### END SOLUTION

from ops_toolkit.parsers import audit_config_dir

ref_counts = Counter(f.rule_id for f in audit_config_dir())
check(len(all_findings) == 57 and Counter(f["rule_id"] for f in all_findings) == ref_counts,
      "57 findings, same per-rule counts as ops_toolkit")
check(len(list(csv.DictReader(open(OUTPUT_DIR / "config_findings.csv")))) == 57, "findings CSV written")

# %% [markdown]
# ## Wrap-up
#
# - `pathlib` + `with open()`; stream big files line by line; write only to `OUTPUT_DIR`.
# - CSV gives strings: convert types deliberately. JSON for APIs, YAML for humans: **`yaml.safe_load` only**.
# - Regex: raw strings, `re.compile`, named groups. A parser **counts and skips** bad lines, it never crashes.
# - Clean data keeps a **rejected list with reasons**: auditors (and you, next month) will ask why.
#
# **Next (1.5):** talk to systems: run commands, check TCP ports, and call REST APIs safely.
