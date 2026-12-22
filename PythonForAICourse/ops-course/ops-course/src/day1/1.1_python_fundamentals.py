# %% [markdown]
# # 1.1 Python fundamentals with network data
#
# **Day 1 · 45 min** — demo 10 · guided 20 · independent 10 · wrap-up 5
#
# **You will:** check your lab environment, use Python's core types (strings, numbers,
# booleans, `None`) on hostnames and ports, and work with IP addresses and subnets in code.
#
# **Running project:** the hostname and subnet helpers you write here become the first
# functions of the *Ops Toolkit* (module 1.7), which Day 2's AI agent uses as its toolbox.
#
# > Exercises marked ⭐ are stretch goals for faster participants. Run cells with **Shift+Enter**.
# > A green ✅ means your answer passed its check; a ❌ shows a hint.

# %% [markdown]
# ## 0. Environment check (2 min)
#
# The lab is pre-built: Python 3.12+, every library, the course data and the mock
# services. In a terminal you would normally do this once:
#
# ```bash
# python -m venv .venv && source .venv/bin/activate     # isolated environment
# pip install -r requirements.txt && pip install -e .    # from the internal mirror
# python scripts/start_services.py                       # mock APIs (keep running)
# python scripts/check_env.py --day1                     # should print READY
# ```
#
# Run the next cell. It should show Python 3.12 or newer and the course data folder.

# %%
import sys
import platform

print("Python", platform.python_version(), "at", sys.executable)

from labkit import DATA_DIR, check  # labkit = small helper package for this course

print("Course data:", DATA_DIR)
print(sorted(p.name for p in DATA_DIR.iterdir()))

# %% [markdown]
# ## 1. Demo: strings are your hostnames (instructor, 5 min)
#
# Follow along: type the code yourself rather than only reading it.

# %%
raw = "  DC1-SRV-DB-03 \n"          # how hostnames often arrive: padded, upper-case

host = raw.strip().lower()           # methods return NEW strings; strings never change in place
print(repr(raw), "->", repr(host))

parts = host.split("-")              # a list of strings
print(parts, len(parts))

site, role = parts[0], parts[1]      # indexing starts at 0
number = int(parts[-1])              # -1 = last element; int() converts text to a number
print(f"site={site} role={role} number={number:02d}")   # f-strings: format anything inline

print(host.startswith("dc1"), "db" in host, host.upper())

# %% [markdown]
# ## 2. Demo: numbers, booleans and `None` (instructor, 5 min)
#
# Ports are integers, utilisation is a float, a check result is a boolean, and a
# missing value is `None` (not `0` and not `""`).

# %%
port = 22
util_pct = 87.456
reachable = True
last_seen = None                     # "unknown" — test it with `is None`

print(type(port), type(util_pct), type(reachable), type(last_seen))
print(f"{util_pct:.1f}%", round(util_pct), 1024 // 3, 1024 % 3, 2 ** 16)

is_well_known = 0 <= port < 1024     # comparisons chain naturally
print("well-known port?", is_well_known)

if last_seen is None:
    print("never seen — investigate")

# Converting text from files: always explicit, and it can fail
print(int("443") + 1)
try:
    int("ssh")
except ValueError as e:
    print("ValueError:", e)

# %% [markdown]
# ## 3. Guided exercises (20 min)
#
# ### Exercise 1 — Normalise and split a hostname
#
# Our convention is `site-role-NN` (e.g. `br03-rtr-01`) or `site-srv-app-NN` for servers
# (e.g. `dc2-srv-db-11`). Complete `describe_host` so it returns a sentence such as
# `"dc2-srv-db-11: role srv at site dc2, unit 11"` for any messy input.

# %%
def describe_host(raw_name):
    ### BEGIN SOLUTION
    host = raw_name.strip().lower()
    parts = host.split("-")
    return f"{host}: role {parts[1]} at site {parts[0]}, unit {int(parts[-1])}"
    ### END SOLUTION


print(describe_host("  DC2-SRV-DB-11 "))
check(describe_host("  DC2-SRV-DB-11 ") == "dc2-srv-db-11: role srv at site dc2, unit 11", "server hostname")
check(describe_host("BR03-RTR-01") == "br03-rtr-01: role rtr at site br03, unit 1", "router hostname",
      hint="int('01') is 1 — use int() on the last part")

# %% [markdown]
# ### Exercise 2 — Classify a port
#
# Return `"well-known"` (0–1023), `"registered"` (1024–49151), `"ephemeral"` (49152–65535)
# or `"invalid"` for anything else. The input may be an `int` **or** a string like `"8443"` or `"ssh"`.

# %%
def classify_port(value):
    ### BEGIN SOLUTION
    try:
        port = int(value)
    except (TypeError, ValueError):
        return "invalid"
    if 0 <= port <= 1023:
        return "well-known"
    if port <= 49151 and port >= 1024:
        return "registered"
    if port <= 65535 and port >= 49152:
        return "ephemeral"
    return "invalid"
    ### END SOLUTION


for p in [22, "443", 8443, 51000, 70000, "ssh", -1]:
    print(f"{p!r:>8} -> {classify_port(p)}")

check([classify_port(p) for p in [22, "443", 8443, 51000]] == ["well-known", "well-known", "registered", "ephemeral"],
      "valid ports classified")
check([classify_port(p) for p in [70000, "ssh", -1]] == ["invalid"] * 3, "invalid ports rejected",
      hint="wrap int(value) in try/except ValueError")

# %% [markdown]
# ### Demo → Exercise 3 — IP addresses and subnets with `ipaddress`
#
# Never parse IPs with `split(".")`: the standard-library `ipaddress` module validates
# them and understands subnets, which is exactly what we need.

# %%
import ipaddress

ip = ipaddress.ip_address("10.10.1.37")
net = ipaddress.ip_network("10.10.0.0/22")

print(ip in net, ip.is_private, net.netmask, net.num_addresses)
print("first/last host:", next(net.hosts()), list(net.hosts())[-1])
print("as /24s:", [str(s) for s in net.subnets(new_prefix=24)])

try:
    ipaddress.ip_address("10.10.0.300")
except ValueError as e:
    print("invalid:", e)

# %% [markdown]
# Now complete the three helpers. They go into the Ops Toolkit later, so keep them small and exact.
#
# - `is_valid_ip(text)` → `True`/`False`, tolerating surrounding spaces.
# - `in_mgmt_subnet(ip, cidr)` → is the address inside the management subnet?
# - `usable_hosts(cidr)` → number of usable host addresses (network and broadcast excluded).

# %%
def is_valid_ip(text):
    ### BEGIN SOLUTION
    try:
        ipaddress.ip_address(text.strip())
        return True
    except ValueError:
        return False
    ### END SOLUTION


def in_mgmt_subnet(ip, cidr):
    ### BEGIN SOLUTION
    return ipaddress.ip_address(ip.strip()) in ipaddress.ip_network(cidr)
    ### END SOLUTION


def usable_hosts(cidr):
    ### BEGIN SOLUTION
    return ipaddress.ip_network(cidr).num_addresses - 2
    ### END SOLUTION


check(is_valid_ip(" 10.101.0.17 ") and not is_valid_ip("10.10.0.300") and not is_valid_ip("n/a"), "is_valid_ip")
check(in_mgmt_subnet("10.10.3.254", "10.10.0.0/22") and not in_mgmt_subnet("10.10.4.1", "10.10.0.0/22"),
      "in_mgmt_subnet", hint="a /22 covers four /24s: 10.10.0.x to 10.10.3.x")
check(usable_hosts("10.101.0.0/24") == 254 and usable_hosts("10.10.0.0/22") == 1022, "usable_hosts")

# %% [markdown]
# ## 4. Independent exercise (10 min) — first look at the real inventory
#
# The next cell loads the first 15 lines of `inventory.csv` as plain text (we learn proper
# CSV handling in module 1.4). For **each data line**:
#
# 1. split it on commas; the hostname is field 0, the management IP field 1 and the subnet field 10;
# 2. print `hostname`, the IP, and `OK` if the IP is valid **and** inside its subnet, otherwise `CHECK`;
# 3. count how many lines are OK and store it in `ok_count`.
#
# Tip: `lines[0]` is the header — skip it with `lines[1:]`.

# %%
lines = (DATA_DIR / "inventory" / "inventory.csv").read_text().splitlines()[:15]
print(lines[0])

ok_count = 0
### BEGIN SOLUTION
for line in lines[1:]:
    fields = line.split(",")
    hostname, ip, subnet = fields[0], fields[1], fields[10]
    good = is_valid_ip(ip) and in_mgmt_subnet(ip, subnet)
    print(f"{hostname:<18} {ip:<15} {'OK' if good else 'CHECK'}")
    if good:
        ok_count += 1
### END SOLUTION

check(ok_count == 14, f"{ok_count} of 14 devices have a valid management IP in their subnet")

# %% [markdown]
# ## ⭐ Stretch — subnet planner (VLSM)
#
# Branch 03 gets a new `/24` (`10.103.0.0/24`). Carve it into subnets for these VLANs,
# **largest first**, each the smallest prefix that fits the hosts needed:
#
# | VLAN | hosts needed |
# |---|---|
# | USERS | 100 |
# | VOICE | 50 |
# | PRINTERS | 20 |
# | MGMT | 10 |
#
# Write `plan_subnets(cidr, needs)` returning a dict `{vlan: "a.b.c.d/nn"}`.
# Hints: the prefix for *n* hosts is `32 - (n + 2 - 1).bit_length()`; walk an
# "next free address" pointer through the block.

# %%
def plan_subnets(cidr, needs):
    ### BEGIN SOLUTION
    block = ipaddress.ip_network(cidr)
    nxt = int(block.network_address)
    plan = {}
    for vlan, hosts in sorted(needs.items(), key=lambda kv: -kv[1]):
        prefix = 32 - (hosts + 2 - 1).bit_length()
        size = 2 ** (32 - prefix)
        nxt = (nxt + size - 1) // size * size          # align to the subnet size
        subnet = ipaddress.ip_network(f"{ipaddress.ip_address(nxt)}/{prefix}")
        if not subnet.subnet_of(block):
            raise ValueError(f"{vlan} does not fit in {cidr}")
        plan[vlan] = str(subnet)
        nxt += size
    return plan
    ### END SOLUTION


plan = plan_subnets("10.103.0.0/24", {"USERS": 100, "VOICE": 50, "PRINTERS": 20, "MGMT": 10})
print(plan)
check(plan == {"USERS": "10.103.0.0/25", "VOICE": "10.103.0.128/26",
               "PRINTERS": "10.103.0.192/27", "MGMT": "10.103.0.224/28"}, "VLSM plan")

# %% [markdown]
# ## Wrap-up
#
# - Strings: `strip()`, `lower()`, `split()`, f-strings. Text from files always needs cleaning.
# - Numbers and `None`: convert explicitly with `int()`/`float()`, and expect `ValueError`.
# - `ipaddress` validates addresses and does subnet maths — never hand-roll it.
#
# **Next (1.2):** a single hostname becomes a whole inventory — lists, dictionaries and sets.
