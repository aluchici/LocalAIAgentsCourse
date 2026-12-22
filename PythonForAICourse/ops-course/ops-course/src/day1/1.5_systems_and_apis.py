# %% [markdown]
# # 1.5 Talking to systems and APIs
#
# **Day 1 · 60 min** — demo 12 · guided 25 · independent 15 · wrap-up 5 (+3 buffer)
#
# **You will:** run local commands safely with `subprocess`, check TCP ports with `socket`,
# call a REST API with `requests` (auth, pagination, errors, retries, TLS), and make slow
# checks fast by running them **in parallel**.
#
# **Running project:** your port check and API helpers become `checks.py` and the API part
# of the *Ops Toolkit* in 1.7. On Day 2 the AI agent calls exactly these functions as tools,
# so the security habits you build here (least privilege, TLS verified, no secrets in code)
# protect the agent too.
#
# > The mock services must be running (`python scripts/start_services.py`). Nothing here
# > touches a real device: ports 2201–2224 on `127.0.0.1` stand in for the network.

# %% [markdown]
# ## 0. Setup: settings and secrets (2 min)
#
# The API token lives in the environment (or the git-ignored `.env` file), **never in code**.
# `labkit.get_settings()` reads it for us. We never print a token: a notebook output,
# a log file or a screen share is enough to leak it. Print a *masked* version instead.

# %%
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from labkit import DATA_DIR, check, get_settings

settings = get_settings()
API = settings.lab_api_url              # http://localhost:8000
TOKEN = settings.lab_api_token          # from LAB_API_TOKEN in the environment / .env


def mask(secret):
    """Show just enough to recognise a secret, never enough to use it."""
    return f"{secret[:4]}…({len(secret)} chars)" if secret else "<missing>"


print("API:", API, "| token:", mask(TOKEN))

# %% [markdown]
# ## 1. Demo: running commands with `subprocess` (instructor, 5 min)
#
# Rules for running commands from Python:
# - pass a **list** of arguments (`["ls", "-l", path]`), not one string;
# - **never `shell=True`** with anything a user, a file or an API (or an LLM!) gave you;
# - always set a `timeout`; use `capture_output=True, text=True` to get the output as strings;
# - `check=True` turns a non-zero exit code into an exception.

# %%
r = subprocess.run(["uname", "-sr"], capture_output=True, text=True, timeout=5)
print("rc =", r.returncode, "| stdout =", r.stdout.strip())

r = subprocess.run(["ls", "-1", str(DATA_DIR / "logs")], capture_output=True, text=True, timeout=5, check=True)
print(r.stdout.split())

try:
    subprocess.run(["ls", "/no/such/dir"], capture_output=True, text=True, timeout=5, check=True)
except subprocess.CalledProcessError as e:
    print("failed with rc", e.returncode, "->", e.stderr.strip())

try:
    subprocess.run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=1)
except subprocess.TimeoutExpired:
    print("TimeoutExpired: the command was killed after 1 s")

# %% [markdown]
# Why a list and not `shell=True`? Imagine the hostname comes from a ticket. With a list, the
# whole text is **one argument**. With `shell=True` the shell interprets `;` and runs a second
# command. We show it once with a harmless `echo` — in real code this could be `rm -rf`.

# %%
hostname_from_ticket = "dc1-core-01; echo INJECTED-COMMAND-RAN"

safe = subprocess.run(["echo", "checking", hostname_from_ticket], capture_output=True, text=True, timeout=5)
print("list args :", safe.stdout.splitlines())

unsafe = subprocess.run(f"echo checking {hostname_from_ticket}", shell=True,   # NEVER do this
                        capture_output=True, text=True, timeout=5)
print("shell=True:", unsafe.stdout.splitlines())

# %% [markdown]
# ## 2. Guided exercises (25 min)
#
# ### Exercise 1 — a safe command runner
#
# Write `run_cmd(args, timeout=5)` that **never raises** and returns a dict
# `{"ok": bool, "rc": int | None, "out": str, "err": str}`:
# - `ok` is `True` only when the exit code is 0;
# - a missing program (`FileNotFoundError`) gives `rc=None` and the error text in `err`;
# - a timeout (`subprocess.TimeoutExpired`) gives `rc=None` and `err="timeout"`.

# %%
def run_cmd(args, timeout=5):
    ### BEGIN SOLUTION
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        return {"ok": False, "rc": None, "out": "", "err": str(e)}
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": None, "out": "", "err": "timeout"}
    return {"ok": r.returncode == 0, "rc": r.returncode, "out": r.stdout.strip(), "err": r.stderr.strip()}
    ### END SOLUTION


print(run_cmd(["hostname"]))
check(run_cmd([sys.executable, "--version"])["ok"], "a working command is ok")
check(run_cmd(["ls", "/no/such/dir"])["rc"] not in (0, None), "a failing command reports its exit code")
check(run_cmd(["no-such-tool-xyz"])["rc"] is None, "a missing program does not crash",
      hint="catch FileNotFoundError")
check(run_cmd([sys.executable, "-c", "import time; time.sleep(3)"], timeout=0.5)["err"] == "timeout",
      "a hanging command is stopped", hint="catch subprocess.TimeoutExpired")

# %% [markdown]
# ### Exercise 2 — ping, if we have it
#
# Lab containers (and hardened servers) often have **no `ping`**. `shutil.which("ping")` returns
# the full path, or `None` if it is not installed. Write `ping_host(host)` that returns
# `{"host": host, "ok": None, "detail": "ping not installed"}` when ping is missing, and otherwise
# runs `ping -c 1 -W 1 <host>` with your `run_cmd` and returns `ok` = `True`/`False`.

# %%
def ping_host(host):
    ### BEGIN SOLUTION
    ping = shutil.which("ping")
    if ping is None:
        return {"host": host, "ok": None, "detail": "ping not installed"}
    r = run_cmd([ping, "-c", "1", "-W", "1", host], timeout=3)
    return {"host": host, "ok": r["ok"], "detail": r["out"].splitlines()[-1] if r["out"] else r["err"]}
    ### END SOLUTION


print("ping found at:", shutil.which("ping"))
res = ping_host("127.0.0.1")
print(res)
check(res["ok"] in (True, False, None) and res["host"] == "127.0.0.1", "ping_host degrades gracefully")
check(shutil.which("ping") is not None or res["detail"] == "ping not installed", "missing ping is reported")

# %% [markdown]
# ### Demo → Exercise 3 — TCP port checks with `socket`
#
# ICMP is often filtered; a TCP connect to the management port tells you more. The lab
# targets answer like SSH servers: they send a banner (`SSH-2.0-...`). A *slow* device accepts
# the connection but takes ~2 s to answer; a *down* one refuses the connection.

# %%
for port in (2201, 2210):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as s:   # with = always closed
            s.settimeout(1.0)
            print(port, "open, banner:", s.recv(64))
    except OSError as e:          # ConnectionRefusedError and timeouts are both OSErrors
        print(port, "closed:", type(e).__name__, e)

# %% [markdown]
# Write `port_state(host, port, timeout=1.0)` returning `"up"` (connected and banner received),
# `"slow"` (connected, but no banner within `timeout` → `socket.timeout`/`TimeoutError`),
# or `"down"` (could not connect: any `OSError`). Catch the timeout **before** `OSError`
# (it is a subclass). The check compares your answer with the `state` column of `lab_targets.csv`.

# %%
import csv

targets = list(csv.DictReader(open(DATA_DIR / "lab_targets.csv")))
print(len(targets), "targets, e.g.", targets[0])


def port_state(host, port, timeout=1.0):
    ### BEGIN SOLUTION
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as s:
            s.settimeout(timeout)
            try:
                s.recv(64)
                return "up"
            except (socket.timeout, TimeoutError):
                return "slow"
    except OSError:
        return "down"
    ### END SOLUTION


t0 = time.perf_counter()
states = [port_state(t["host"], t["port"]) for t in targets]
print(f"sequential: {time.perf_counter() - t0:.2f} s")
wrong = [t["hostname"] for t, s in zip(targets, states) if s != t["state"]]
check(not wrong, "every lab target classified correctly", hint=f"mismatches: {wrong}")

# %% [markdown]
# ### Demo: sequential vs parallel
#
# Each check mostly **waits** for the network. Threads let many waits overlap:
# `ThreadPoolExecutor.map(fn, items)` runs `fn` on each item in a pool of threads and gives
# the results back **in input order**. Sequential time ≈ the *sum* of all waits; parallel ≈ the
# *longest* one. Here only one target is slow, so the gain is small; with 240 real devices and
# a few timing out, sequential takes minutes. The REST API below makes the difference obvious.

# %%
def state_of(t):
    return port_state(t["host"], t["port"])


t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=16) as pool:
    par_states = list(pool.map(state_of, targets))
print(f"parallel: {time.perf_counter() - t0:.2f} s, same answers: {par_states == states}")

# %% [markdown]
# ### Demo: REST with `requests` (instructor, 5 min)
#
# `GET /health` needs no login. Everything under `/api/` needs `Authorization: Bearer <token>`.
# Always pass a `timeout` (without one, a hung server hangs your script forever).
# A `requests.Session` keeps headers and TCP connections between calls.

# %%
print(requests.get(f"{API}/health", timeout=5).json())

r = requests.get(f"{API}/api/v1/devices", timeout=5)               # no token
print(r.status_code, r.json())

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"   # careful: printing session.headers leaks it

r = session.get(f"{API}/api/v1/devices", params={"site": "dc1", "limit": 3}, timeout=5)
r.raise_for_status()                                    # turns 4xx/5xx into an exception
page = r.json()
print({k: v for k, v in page.items() if k != "items"})
print([d["hostname"] for d in page["items"]])

# %% [markdown]
# ### Exercise 4 — follow the pages
#
# The API returns at most `limit` items (max 100) and a `next_offset`, which is `None` on the
# last page. Write `list_all_devices(session, **filters)` that keeps asking with
# `params={**filters, "limit": 50, "offset": offset}` until `next_offset` is `None`, and returns
# one list with every device.

# %%
def list_all_devices(session, **filters):
    ### BEGIN SOLUTION
    devices, offset = [], 0
    while offset is not None:
        r = session.get(f"{API}/api/v1/devices", params={**filters, "limit": 50, "offset": offset}, timeout=10)
        r.raise_for_status()
        page = r.json()
        devices.extend(page["items"])
        offset = page["next_offset"]
    return devices
    ### END SOLUTION


all_devices = list_all_devices(session)
dc1 = list_all_devices(session, site="dc1")
print(len(all_devices), "devices,", len(dc1), "in dc1")
check(len(all_devices) == 240, "all 240 devices across 5 pages", hint="loop while next_offset is not None")
check(len(dc1) == 90 and len({d["hostname"] for d in dc1}) == 90, "filters are passed on and no page is repeated")

# %% [markdown]
# ### Exercise 5 — 20 status calls in parallel
#
# `GET /api/v1/devices/{hostname}/status` takes 0.3–1.2 s **on purpose** (like a real device
# poll). Five sequential calls first, to feel it:

# %%
def get_status(hostname):
    r = session.get(f"{API}/api/v1/devices/{hostname}/status", timeout=5)
    r.raise_for_status()
    return r.json()


dc1_page = session.get(f"{API}/api/v1/devices", params={"site": "dc1", "limit": 100}, timeout=5).json()["items"]
network = [d["hostname"] for d in dc1_page if d["role"] != "server"]     # the 20 network devices in dc1
t0 = time.perf_counter()
for h in network[:5]:
    s = get_status(h)
    print(f"{h:<14} reachable={s['reachable']}")
seq_5 = time.perf_counter() - t0
print(f"5 sequential calls: {seq_5:.1f} s  → all 20 would take ~{seq_5 * 4:.0f} s")

# %% [markdown]
# Now get the status of **all 20** `network` devices with a `ThreadPoolExecutor(max_workers=10)`
# and `get_status`. Store the list of results in `statuses` (same order as `network`) and the
# hostnames whose `reachable` is `False` in `unreachable`.

# %%
t0 = time.perf_counter()
### BEGIN SOLUTION
with ThreadPoolExecutor(max_workers=10) as pool:
    statuses = list(pool.map(get_status, network))
unreachable = [s["hostname"] for s in statuses if not s["reachable"]]
### END SOLUTION
elapsed = time.perf_counter() - t0
print(f"20 parallel calls: {elapsed:.1f} s; unreachable: {unreachable}")

check(len(statuses) == 20 and [s["hostname"] for s in statuses] == network, "20 results, in input order")
check(sorted(unreachable) == ["dc1-fw-01", "dc1-rtr-02"], "unreachable devices found")
check(elapsed < seq_5 * 4 * 0.6, f"parallel ({elapsed:.1f} s) clearly beats sequential (~{seq_5 * 4:.0f} s)",
      hint="use pool.map(get_status, network) inside the with-block")

# %% [markdown]
# ### Demo: writes, least privilege and errors (instructor, 4 min)
#
# Creating a ticket is a **write** (`POST`). The lab also has a **read-only** token
# (`lab-readonly-change-me`): a monitoring script that only reads should get that one, so a bug
# (or a hijacked AI agent, Day 2) cannot change anything. The server answers `403 Forbidden`.

# %%
ticket = {"hostname": "dc1-acc-04", "short_description": "[1.5 demo] mgmt port unreachable",
          "category": "network", "priority": "P4", "opened_by": "course-1.5"}

r = session.post(f"{API}/api/v1/tickets", json=ticket, timeout=5)
print(r.status_code, r.json()["ticket_id"], r.json()["assignment_group"])

readonly = requests.Session()
readonly.headers["Authorization"] = "Bearer lab-readonly-change-me"   # in real life: also from the env
print("read with RO token :", readonly.get(f"{API}/api/v1/tickets", params={"limit": 1}, timeout=5).status_code)
r = readonly.post(f"{API}/api/v1/tickets", json=ticket, timeout=5)
print("write with RO token:", r.status_code, r.json())

try:
    session.get(f"{API}/api/v1/devices/no-such-host", timeout=5).raise_for_status()
except requests.HTTPError as e:
    print("HTTPError:", e.response.status_code, e.response.json()["detail"])

try:
    session.get(f"{API}/api/v1/devices/dc1-core-01/status", timeout=0.1)   # server needs ≥ 0.3 s
except requests.Timeout as e:
    print("Timeout:", type(e).__name__)

# %% [markdown]
# ### Exercise 6 — retries with backoff (GET only)
#
# Networks blip. Retrying is fine for a **GET** (reading twice changes nothing) but dangerous
# for a POST (you could open the same ticket twice). Write `get_with_retry(...)`:
# - try up to `retries` times; append the attempt number (1, 2, …) to `log` at each try;
# - retry on `requests.ConnectionError`, `requests.Timeout`, and status 502/503/504;
# - between tries sleep `backoff * 2 ** (attempt - 1)` seconds (0.2, 0.4, …);
# - **do not retry** other errors (a 404 will not fix itself): call `raise_for_status()`;
# - after the last failed try, let the exception propagate.

# %%
RETRYABLE = {502, 503, 504}


def get_with_retry(session, url, *, params=None, retries=3, backoff=0.2, timeout=5, log=None):
    log = [] if log is None else log
    ### BEGIN SOLUTION
    for attempt in range(1, retries + 1):
        log.append(attempt)
        try:
            r = session.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries:
                raise
        else:
            if r.status_code not in RETRYABLE or attempt == retries:
                r.raise_for_status()
                return r
        time.sleep(backoff * 2 ** (attempt - 1))
    ### END SOLUTION


log = []
r = get_with_retry(session, f"{API}/api/v1/devices/dc1-core-01", log=log)
check(r.status_code == 200 and log == [1], "success on the first try")

log = []
try:
    get_with_retry(session, f"{API}/api/v1/devices/no-such-host", log=log)
    check(False, "a 404 must raise")
except requests.HTTPError:
    check(log == [1], "404 is not retried", hint="only retry ConnectionError, Timeout and 502/503/504")

log = []
try:
    get_with_retry(session, f"{API}/api/v1/devices/dc1-core-01/status", timeout=0.05, log=log)
    check(False, "a timeout on every try must raise")
except requests.Timeout:
    check(log == [1, 2, 3], "timeouts are retried 3 times, then raised", hint=f"attempts made: {log}")

# %% [markdown]
# ### Exercise 7 — TLS: verify against the bank's CA
#
# Internal services use certificates signed by an **internal CA** that is not in Python's
# default trust store, so a plain request fails. The fix is to trust that CA explicitly:
# `verify=settings.lab_ca_bundle` (here `certs/lab-ca.pem`).
#
# **`verify=False` is never acceptable**: it accepts *any* certificate, so anyone on the path
# can impersonate the server and read your token. It also fails every audit. Warnings about
# it are not "noise to silence"; they are a finding.
#
# Fetch `GET {HTTPS}/api/v1/devices/dc1-core-01` once with the default trust store (store the
# exception you get in `tls_error`), then once with the lab CA bundle (store the response in `r`).
# Pass the token header yourself: `headers={"Authorization": f"Bearer {TOKEN}"}`.

# %%
HTTPS = settings.lab_api_https_url       # https://localhost:8443
auth = {"Authorization": f"Bearer {TOKEN}"}
print("CA bundle:", settings.lab_ca_bundle)

tls_error = None
### BEGIN SOLUTION
try:
    requests.get(f"{HTTPS}/api/v1/devices/dc1-core-01", headers=auth, timeout=5)
except requests.exceptions.SSLError as e:
    tls_error = e
r = requests.get(f"{HTTPS}/api/v1/devices/dc1-core-01", headers=auth, timeout=5, verify=settings.lab_ca_bundle)
### END SOLUTION

msg = str(tls_error)
print("default trust store ->", type(tls_error).__name__, msg[msg.find("certificate verify"):][:70])
print("lab CA bundle       ->", r.status_code, r.json()["hostname"], r.json()["mgmt_ip"])
check(isinstance(tls_error, requests.exceptions.SSLError), "unknown CA is rejected by default")
check(r.status_code == 200 and r.json()["hostname"] == "dc1-core-01", "verified TLS with the lab CA",
      hint="verify=settings.lab_ca_bundle — never verify=False")

# %% [markdown]
# > Tip for corporate laptops: if `REQUESTS_CA_BUNDLE` is set in your environment, `requests`
# > uses it **instead of** a `Session`'s `verify` setting. Passing `verify=` on each call (as above)
# > always wins.

# %% [markdown]
# ## 3. Independent exercise (15 min) — the morning reachability run
#
# Combine everything into `morning_run()`:
# 1. check all lab targets **in parallel** with `port_state`;
# 2. for every target that is `"down"`, make sure there is **one** open ticket: look up
#    `GET /api/v1/tickets?hostname=<h>&status=open` and only `POST` a new one (P3, category
#    `network`, `opened_by="morning-run"`) if no open ticket's `short_description` starts with
#    `"[morning-run]"`. Running the script twice must not create duplicates (*idempotent*);
# 3. return a dict `{"checked": int, "down": [hostnames], "created": [ticket_ids]}`.
#
# Other people share this API, so there may already be tickets: don't assume an empty system.

# %%
PREFIX = "[morning-run]"


def morning_run():
    ### BEGIN SOLUTION
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(state_of, targets))
    down = [t["hostname"] for t, s in zip(targets, results) if s == "down"]
    created = []
    for h in down:
        existing = get_with_retry(session, f"{API}/api/v1/tickets",
                                  params={"hostname": h, "status": "open", "limit": 200}).json()["items"]
        if any(t["short_description"].startswith(PREFIX) for t in existing):
            continue
        body = {"hostname": h, "short_description": f"{PREFIX} {h} management port unreachable",
                "description": "TCP check of the management port failed (connection refused).",
                "category": "network", "priority": "P3", "opened_by": "morning-run"}
        r = session.post(f"{API}/api/v1/tickets", json=body, timeout=10)   # no retry on POST
        r.raise_for_status()
        created.append(r.json()["ticket_id"])
    return {"checked": len(results), "down": down, "created": created}
    ### END SOLUTION


first = morning_run()
second = morning_run()
print(first, second, sep="\n")


def open_morning_tickets(h):
    items = session.get(f"{API}/api/v1/tickets", params={"hostname": h, "status": "open", "limit": 200},
                        timeout=10).json()["items"]
    return [t for t in items if t["short_description"].startswith(PREFIX)]


check(first["checked"] == 24 and sorted(first["down"]) == ["dc1-acc-04", "dc1-acc-06"], "down devices found")
check(second["created"] == [], "second run creates no duplicates", hint="look up open tickets before POSTing")
check(all(len(open_morning_tickets(h)) >= 1 for h in first["down"]), "every down device has an open ticket")

# %% [markdown]
# ## ⭐ Stretch — asyncio + httpx with a concurrency limit
#
# Threads are fine for tens of calls. For hundreds, `asyncio` with an async HTTP client uses one
# thread and many cheap *coroutines*. Always **limit concurrency** (`asyncio.Semaphore`) so you do
# not hammer a production API. Jupyter already runs an event loop, so you can `await` at top level.
#
# Write `fetch_all(hostnames, limit=5)` that uses one `httpx.AsyncClient` and a `Semaphore(limit)`
# to get all statuses, and track the **highest number of calls in flight** in `peak["max"]`.

# %%
import asyncio

import httpx

peak = {"now": 0, "max": 0}


async def fetch_all(hostnames, limit=5):
    ### BEGIN SOLUTION
    sem = asyncio.Semaphore(limit)
    async with httpx.AsyncClient(base_url=API, headers=auth, timeout=5) as client:
        async def one(h):
            async with sem:
                peak["now"] += 1
                peak["max"] = max(peak["max"], peak["now"])
                try:
                    r = await client.get(f"/api/v1/devices/{h}/status")
                    r.raise_for_status()
                    return r.json()
                finally:
                    peak["now"] -= 1
        return await asyncio.gather(*(one(h) for h in hostnames))
    ### END SOLUTION


t0 = time.perf_counter()
async_statuses = await fetch_all(network, limit=5)
print(f"{len(async_statuses)} statuses in {time.perf_counter() - t0:.1f} s, peak concurrency {peak['max']}")
check(len(async_statuses) == 20 and peak["max"] <= 5, "all statuses fetched, never more than 5 in flight")

# %% [markdown]
# ## Wrap-up: the reference client bundles these habits
#
# `ops_toolkit.api.LabClient` (used on Day 2) does everything from this module for you: token from
# the environment, a timeout on every call, retries with backoff **for GET only**, pagination,
# TLS verified against the lab CA, clear `LabAPIError`s, and a `repr` that never shows the token.

# %%
from ops_toolkit import LabAPIError, LabClient

client = LabClient()
print(client)                                    # no token in the output
print(len(client.list_devices(site="dc1")), "dc1 devices;", client.device_status("dc1-core-01")["reachable"])
try:
    client.get_device("no-such-host")
except LabAPIError as e:
    print("LabAPIError", e.status, e.detail)
check(TOKEN not in repr(client), "the client never prints its token")

# %% [markdown]
# - `subprocess.run([...], timeout=..., capture_output=True, text=True)`: list args, never `shell=True`
#   with outside input; `shutil.which` before relying on a tool.
# - Network waits overlap: `ThreadPoolExecutor.map` turns 15 s of sequential calls into ~2 s.
# - REST: token from the environment, `timeout` always, `raise_for_status()`, follow pagination,
#   retry GETs only, least-privilege tokens (403 is the system working).
# - TLS: `verify=<CA bundle>`, **never** `verify=False`.
#
# **Next (1.6):** classes, decorators and data models — the patterns behind scikit-learn,
# PyTorch, LangChain tools and LLM structured output.
