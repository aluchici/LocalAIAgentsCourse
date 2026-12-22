# %% [markdown]
# # 1.6 Classes, decorators and data models
#
# **Day 1 · 45 min** — demo 8 · guided 22 · independent 10 · wrap-up 5
#
# **You will:** write small classes (a device, a "fit/predict" detector, a family of checks),
# build decorators that time, retry and log any function, and validate messy data with Pydantic.
#
# **Running project:** Day 2's libraries are built from exactly these patterns:
# scikit-learn's `model.fit()`, PyTorch's `nn.Module.forward`, LangChain's `@tool`, and LLM
# *structured output* (a Pydantic model's JSON schema). We build mini versions now, so tomorrow
# nothing is magic. The `Device` model and the `@audited` decorator go into the Ops Toolkit (1.7).

# %%
import functools
import inspect
import json
import socket
import statistics
import time

from labkit import DATA_DIR, check

# %% [markdown]
# ## 1. Demo: a class bundles data and behaviour (instructor, 4 min)
#
# A **class** is a blueprint; each **object** (instance) has its own attributes.
# `__init__` runs when you create one; `self` is "this object". `__repr__` controls how it prints.

# %%
class Device:
    def __init__(self, hostname, mgmt_ip, role, criticality="medium"):
        self.hostname = hostname.strip().lower()   # attributes: data stored on the object
        self.mgmt_ip = mgmt_ip
        self.role = role
        self.criticality = criticality
        self.checks = []                            # each object gets its own fresh list

    def is_network(self):                           # a method: a function that gets `self`
        return self.role in {"core", "dist", "access", "router", "firewall"}

    def record(self, ok):
        self.checks.append(ok)

    def __repr__(self):
        return f"Device({self.hostname!r}, {self.mgmt_ip!r}, role={self.role!r})"


core = Device("  DC1-CORE-01 ", "10.10.0.11", "core", "critical")
web = Device("dc1-srv-web-06", "10.10.0.56", "server")
core.record(True)
print(core, core.is_network(), core.checks)
print(web, web.is_network(), web.checks)

# %% [markdown]
# ## 2. Guided exercises (22 min)
#
# ### Exercise 1 — add behaviour to `Device`
#
# `TrackedDevice(Device)` inherits everything from `Device` (more on inheritance in Exercise 3). Complete `availability()` (share of `True` in `self.checks`, as a float
# between 0 and 1, or `None` if there are no checks yet) and `__eq__` (two devices are equal when
# their hostnames are equal).

# %%
class TrackedDevice(Device):        # reuse everything from Device, add two methods
    def availability(self):
        ### BEGIN SOLUTION
        if not self.checks:
            return None
        return sum(self.checks) / len(self.checks)
        ### END SOLUTION

    def __eq__(self, other):
        ### BEGIN SOLUTION
        return isinstance(other, Device) and self.hostname == other.hostname
        ### END SOLUTION


d = TrackedDevice("dc1-dist-01", "10.10.0.13", "dist")
check(d.availability() is None, "no checks yet → None")
for ok in [True, True, False, True]:
    d.record(ok)
check(d.availability() == 0.75, "3 of 4 checks ok → 0.75", hint="True counts as 1 in sum()")
check(d == TrackedDevice(" DC1-DIST-01", "x", "dist") and d != TrackedDevice("dc1-dist-02", "x", "dist"),
      "devices compare by hostname")

# %% [markdown]
# ### Exercise 2 — a `fit` / `predict` class (how scikit-learn works)
#
# Every scikit-learn model is a class: `model.fit(training_data)` **learns** numbers and stores them
# on the object (by convention the names end with `_`), then `model.predict(new_data)` uses them.
# Build the simplest anomaly detector: `fit(values)` learns `mean_` and `std_` and sets
# `threshold_ = mean_ + k * std_`; `predict(x)` returns `True` if `x` is above the threshold.
# `fit` must `return self` so you can chain `ThresholdDetector().fit(v).predict(x)`.
# Calling `predict` before `fit` should raise `RuntimeError`.

# %%
class ThresholdDetector:
    def __init__(self, k=3.0):
        self.k = k
        self.threshold_ = None

    def fit(self, values):
        ### BEGIN SOLUTION
        self.mean_ = statistics.fmean(values)
        self.std_ = statistics.pstdev(values)
        self.threshold_ = self.mean_ + self.k * self.std_
        return self
        ### END SOLUTION

    def predict(self, x):
        ### BEGIN SOLUTION
        if self.threshold_ is None:
            raise RuntimeError("call fit() first")
        return x > self.threshold_
        ### END SOLUTION


# CPU of one core switch over 4 weeks (from 1.4's CSV skills)
import csv

cpu = [float(r["cpu_pct"]) for r in csv.DictReader(open(DATA_DIR / "metrics" / "device_metrics.csv"))
       if r["hostname"] == "dc1-core-01" and r["cpu_pct"]]
det = ThresholdDetector(k=3).fit(cpu)
print(f"{len(cpu)} samples, mean {det.mean_:.1f}, std {det.std_:.1f}, threshold {det.threshold_:.1f}")
print("anomalies:", sum(det.predict(x) for x in cpu))

check(abs(det.threshold_ - (statistics.fmean(cpu) + 3 * statistics.pstdev(cpu))) < 1e-9, "threshold = mean + 3σ")
check(det.predict(99.0) and not det.predict(det.mean_), "predict compares with the threshold")
try:
    ThresholdDetector().predict(50)
    check(False, "predict before fit must raise")
except RuntimeError:
    check(True, "predict before fit raises RuntimeError")

# %% [markdown]
# ### Exercise 3 — inheritance: one interface, many checks (how PyTorch works)
#
# A **base class** defines the interface; **subclasses** fill in the details. `BaseCheck.run()`
# handles timing and errors once, for every check, and calls `self.probe()`, which each subclass
# implements. PyTorch does the same: you subclass `nn.Module` and write `forward()`; calling the
# model runs PyTorch's machinery around *your* `forward`.
#
# Implement `TcpCheck.probe()` (connect to `self.host:self.port` with `socket.create_connection`,
# timeout 1 s; return `"connected"`) and `ApiCheck.probe()` (GET `self.url` with `requests`,
# timeout 2 s, `raise_for_status()`; return `f"HTTP {status_code}"`).

# %%
import requests


class BaseCheck:
    name = "base"

    def probe(self):
        raise NotImplementedError("subclasses implement probe()")

    def run(self):
        start = time.perf_counter()
        try:
            detail, ok = self.probe(), True
        except Exception as e:          # a check reports failures; it never crashes the caller
            detail, ok = f"{type(e).__name__}: {e}", False
        return {"check": self.name, "ok": ok, "detail": detail,
                "ms": round((time.perf_counter() - start) * 1000, 1)}


class TcpCheck(BaseCheck):
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.name = f"tcp {host}:{port}"

    def probe(self):
        ### BEGIN SOLUTION
        with socket.create_connection((self.host, self.port), timeout=1.0):
            return "connected"
        ### END SOLUTION


class ApiCheck(BaseCheck):
    def __init__(self, url):
        self.url = url
        self.name = f"api {url}"

    def probe(self):
        ### BEGIN SOLUTION
        r = requests.get(self.url, timeout=2)
        r.raise_for_status()
        return f"HTTP {r.status_code}"
        ### END SOLUTION


suite = [TcpCheck("127.0.0.1", 2201), TcpCheck("127.0.0.1", 2210),
         ApiCheck("http://localhost:8000/health"), ApiCheck("http://localhost:8000/nope")]
results = [c.run() for c in suite]       # same call for every kind of check
for res in results:
    print(res)
check([res["ok"] for res in results] == [True, False, True, False], "each check reports up/down correctly")
check(isinstance(suite[0], BaseCheck) and results[2]["detail"] == "HTTP 200", "subclasses share BaseCheck.run")

# %% [markdown]
# ### Demo: decorators step by step (instructor, 4 min)
#
# Functions are objects: you can pass them to other functions and return new ones.
# A **decorator** takes a function and returns a wrapped version. `@timed` above a `def` is just
# shorthand for `f = timed(f)`. `functools.wraps` keeps the original name and docstring
# (Day 2's tool registry reads them!).

# %%
def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):            # *args, **kwargs: accept any arguments, pass them on
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"[timed] {fn.__name__} took {(time.perf_counter() - start) * 1000:.0f} ms")
    return wrapper


@timed
def slow_lookup(hostname):
    """Pretend to query the CMDB."""
    time.sleep(0.2)
    return hostname.upper()


print(slow_lookup("dc1-core-01"))
print(slow_lookup.__name__, "|", slow_lookup.__doc__)

# %% [markdown]
# ### Exercise 4 — `@retry(times=3)`: a decorator with arguments
#
# A decorator that takes arguments is a function that **returns a decorator** (three levels).
# Complete `wrapper`: call `fn`; if it raises one of `exceptions`, sleep `delay` seconds and try
# again, at most `times` attempts in total; re-raise the last error.

# %%
def retry(times=3, delay=0.05, exceptions=(ConnectionError, TimeoutError)):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            ### BEGIN SOLUTION
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times:
                        raise
                    time.sleep(delay)
            ### END SOLUTION
        return wrapper
    return decorator


calls = []


@retry(times=3)
def flaky_poll(hostname):
    calls.append(hostname)
    if len(calls) < 3:
        raise ConnectionError("link flap")
    return f"{hostname}: ok"


print(flaky_poll("br03-rtr-01"), calls)
check(len(calls) == 3, "succeeds on the third attempt")

calls.clear()


@retry(times=2)
def always_down(hostname):
    calls.append(hostname)
    raise TimeoutError("no answer")


try:
    always_down("dc1-acc-04")
    check(False, "must re-raise after the last attempt")
except TimeoutError:
    check(len(calls) == 2, "gives up after 2 attempts and re-raises")


@retry(times=3)
def bad_input(x):
    calls.append(x)
    raise ValueError("bad input is not retried")


calls.clear()
try:
    bad_input(1)
except ValueError:
    check(calls == [1], "other exceptions are not retried", hint="only catch `exceptions`")

# %% [markdown]
# ### Exercise 5 — `@audited`: who did what, when
#
# In a bank every action is logged. Write `audited(fn)` that appends one dict per call to
# `AUDIT_LOG`: `{"action": fn.__name__, "args": <dict of argument name → value>, "status": "ok" or
# "error", "error": <message, only on error>}` and then returns the result (or re-raises).
# `inspect.signature(fn).bind(*args, **kwargs).arguments` gives the name → value dict.
# **Mask** any argument whose name contains `token` or `password` as `"***"`.

# %%
AUDIT_LOG = []
SECRET_WORDS = ("token", "password")


def audited(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        ### BEGIN SOLUTION
        arguments = inspect.signature(fn).bind(*args, **kwargs).arguments
        event = {"action": fn.__name__,
                 "args": {k: "***" if any(w in k.lower() for w in SECRET_WORDS) else v
                          for k, v in arguments.items()}}
        try:
            result = fn(*args, **kwargs)
            event["status"] = "ok"
            return result
        except Exception as e:
            event.update(status="error", error=str(e))
            raise
        finally:
            AUDIT_LOG.append(event)
        ### END SOLUTION
    return wrapper


@audited
def restart_interface(hostname, interface, api_token):
    if not interface.startswith(("Gi", "Te")):
        raise ValueError(f"unknown interface {interface}")
    return f"{hostname} {interface} restarted"


restart_interface("dc1-acc-01", "Gi1/0/7", api_token="s3cr3t-value")
try:
    restart_interface("dc1-acc-01", "Fa0/1", "s3cr3t-value")
except ValueError:
    pass
print(json.dumps(AUDIT_LOG, indent=1))
check(len(AUDIT_LOG) == 2 and [e["status"] for e in AUDIT_LOG] == ["ok", "error"], "every call audited")
check(AUDIT_LOG[0]["args"]["interface"] == "Gi1/0/7", "arguments recorded by name")
check("s3cr3t" not in json.dumps(AUDIT_LOG), "secrets are masked", hint="check the argument *name*")

# %% [markdown]
# ### Exercise 6 — a `@tool` registry (exactly what LangChain's `@tool` does)
#
# An AI agent cannot read your code. It sees a **list of tools**: name, description and a JSON
# schema of the parameters. LangChain's `@tool` builds that from the function itself: name from
# `fn.__name__`, description from the docstring, schema from the **type hints**.
#
# Complete `tool(fn)`: store `{"name", "description", "parameters", "fn"}` in `TOOLS[fn.__name__]`
# and return `fn` unchanged. `parameters` is a JSON schema:
# `{"type": "object", "properties": {name: {"type": ...}}, "required": [names without default]}`.
# Map Python types with `PY_TO_JSON`; `inspect.signature(fn).parameters` gives each parameter's
# `.annotation` and `.default` (which is `inspect.Parameter.empty` when there is none).

# %%
TOOLS = {}
PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def tool(fn):
    ### BEGIN SOLUTION
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        props[name] = {"type": PY_TO_JSON.get(p.annotation, "string")}
        if p.default is inspect.Parameter.empty:
            required.append(name)
    TOOLS[fn.__name__] = {"name": fn.__name__, "description": inspect.getdoc(fn) or "",
                          "parameters": {"type": "object", "properties": props, "required": required},
                          "fn": fn}
    return fn
    ### END SOLUTION


@tool
def device_status(hostname: str) -> dict:
    """Get the live status (reachable, latency, CPU) of one device."""
    return {"hostname": hostname, "reachable": True}


@tool
def open_ticket(hostname: str, summary: str, priority: int = 3) -> str:
    """Open an incident ticket for a device."""
    return f"ticket for {hostname} (P{priority}): {summary}"


print(json.dumps({k: {x: v[x] for x in v if x != "fn"} for k, v in TOOLS.items()}, indent=1))
check(set(TOOLS) == {"device_status", "open_ticket"}, "both tools registered")
check(TOOLS["open_ticket"]["parameters"]["properties"]["priority"] == {"type": "integer"}
      and TOOLS["open_ticket"]["parameters"]["required"] == ["hostname", "summary"],
      "schema built from type hints and defaults")
check(TOOLS["device_status"]["description"].startswith("Get the live status"), "description = docstring")

# What an agent framework does with the model's answer: look up the tool by name, call it with JSON args
llm_tool_call = {"name": "open_ticket", "arguments": '{"hostname": "dc1-acc-04", "summary": "port down"}'}
print(TOOLS[llm_tool_call["name"]]["fn"](**json.loads(llm_tool_call["arguments"])))

# %% [markdown]
# ## 3. Independent exercise (10 min) — a Pydantic model for messy CMDB rows
#
# Pydantic classes declare fields with type hints; creating an object **validates and converts**
# the input or raises `ValidationError` listing every problem. `@field_validator` adds your own
# cleaning rules (`mode="before"` runs on the raw value). On Day 2 the same model's
# `model_json_schema()` tells an LLM exactly what JSON to return (structured output).
#
# Complete `DeviceRow` so that every row of `inventory_messy.csv` either becomes a clean object or
# is rejected with a reason:
# - `hostname`: stripped and lower-cased;
# - `mgmt_ip`: must be a valid IP (`ipaddress.ip_address` raises `ValueError` → rejected);
# - `criticality`: one of low/medium/high/critical, case-insensitive; empty → `"medium"`;
# - `pci_scope`: `True` for `true/yes/y/1` (any case), otherwise `False`;
# - `last_patched`: a `date`, accepting `YYYY-MM-DD` and `DD/MM/YYYY`; empty → `None`.
#
# Then load the file: skip lines starting with `#` or `TOTAL,`, count `valid` objects in `good`
# and store `(row_number, short error)` tuples in `bad`.

# %%
import ipaddress
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ValidationError, field_validator


class DeviceRow(BaseModel):
    hostname: str
    mgmt_ip: str
    site: str
    role: str
    criticality: Literal["low", "medium", "high", "critical"] = "medium"
    pci_scope: bool = False
    last_patched: date | None = None

    @field_validator("hostname", mode="before")
    @classmethod
    def clean_hostname(cls, v):
        ### BEGIN SOLUTION
        return str(v).strip().lower()
        ### END SOLUTION

    @field_validator("mgmt_ip", mode="before")
    @classmethod
    def valid_ip(cls, v):
        ### BEGIN SOLUTION
        return str(ipaddress.ip_address(str(v).strip()))
        ### END SOLUTION

    @field_validator("criticality", mode="before")
    @classmethod
    def clean_crit(cls, v):
        ### BEGIN SOLUTION
        return str(v).strip().lower() or "medium"
        ### END SOLUTION

    @field_validator("pci_scope", mode="before")
    @classmethod
    def yes_no(cls, v):
        ### BEGIN SOLUTION
        return str(v).strip().lower() in ("true", "yes", "y", "1")
        ### END SOLUTION

    @field_validator("last_patched", mode="before")
    @classmethod
    def parse_date(cls, v):
        ### BEGIN SOLUTION
        v = str(v or "").strip()
        if not v:
            return None
        for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(v, fmt).date()
            except ValueError:
                pass
        raise ValueError(f"unrecognised date {v!r}")
        ### END SOLUTION


with open(DATA_DIR / "inventory" / "inventory_messy.csv", newline="") as f:
    lines = [ln for ln in f if ln.strip() and not ln.startswith(("#", "TOTAL,"))]
rows = list(csv.DictReader(lines))

good, bad = [], []
### BEGIN SOLUTION
for i, row in enumerate(rows, start=1):
    try:
        good.append(DeviceRow(**row))
    except ValidationError as e:
        bad.append((i, e.errors()[0]["msg"]))
### END SOLUTION

print(len(rows), "rows →", len(good), "valid,", len(bad), "rejected:", bad)
print(good[0])
print(good[0].model_dump())
check(len(good) == 60 and len(bad) == 2, "60 valid rows, 2 bad IPs rejected",
      hint="extra CSV columns are ignored by default; only mgmt_ip should fail")
check(all(d.hostname == d.hostname.strip().lower() for d in good), "hostnames normalised")
check(DeviceRow(hostname="X-01 ", mgmt_ip="10.0.0.1", site="s", role="r", criticality="HIGH ",
                pci_scope="Y", last_patched="21/07/2026").model_dump()
      == {"hostname": "x-01", "mgmt_ip": "10.0.0.1", "site": "s", "role": "r", "criticality": "high",
          "pci_scope": True, "last_patched": date(2026, 7, 21)}, "every field cleaned")

# %% [markdown]
# Duplicates are a separate rule (the reference `ops_toolkit.load_inventory` keeps the first
# occurrence and ends with 58). And this is what an LLM receives on Day 2 when we ask it to
# return a `DeviceRow`: the JSON schema. Pydantic then validates whatever the model answers.

# %%
schema = DeviceRow.model_json_schema()
print(json.dumps(schema["properties"]["criticality"]), "| required:", schema["required"])

llm_answer = '{"hostname": "BR03-RTR-01", "mgmt_ip": "10.103.0.11", "site": "br03", "role": "router", "criticality": "urgent"}'
try:
    DeviceRow.model_validate_json(llm_answer)
except ValidationError as e:
    print("rejected LLM output:", e.errors()[0]["loc"], e.errors()[0]["msg"])
check(set(schema["required"]) == {"hostname", "mgmt_ip", "site", "role"}, "schema lists required fields")

# %% [markdown]
# ## ⭐ Stretch — an OpenAI-style tool schema with `pydantic.create_model`
#
# Your `@tool` only knew six types. Real frameworks let **Pydantic** build the schema, so
# `Literal`, `list[str]`, defaults and descriptions all work. Write `openai_tool(fn)` that builds
# a model from the signature with `create_model(fn.__name__, **fields)` where each field is
# `(annotation, default)` (use `...` when there is no default), and returns
# `{"type": "function", "function": {"name", "description", "parameters": <model JSON schema>}}`.

# %%
from pydantic import create_model


def openai_tool(fn):
    ### BEGIN SOLUTION
    fields = {name: (p.annotation, ... if p.default is inspect.Parameter.empty else p.default)
              for name, p in inspect.signature(fn).parameters.items()}
    params = create_model(fn.__name__, **fields).model_json_schema()
    params.pop("title", None)
    return {"type": "function",
            "function": {"name": fn.__name__, "description": inspect.getdoc(fn) or "", "parameters": params}}
    ### END SOLUTION


def request_block(ip: str, reason: str, duration_hours: int = 24,
                  severity: Literal["low", "high"] = "high", tickets: list[str] | None = None) -> dict:
    """Request a firewall block (needs four-eyes approval)."""
    return {}


spec = openai_tool(request_block)
print(json.dumps(spec, indent=1))
p = spec["function"]["parameters"]
check(spec["function"]["name"] == "request_block" and p["required"] == ["ip", "reason"], "name and required")
check(p["properties"]["severity"]["enum"] == ["low", "high"] and "array" in json.dumps(p["properties"]["tickets"]),
      "Literal and list[str] understood")

# %% [markdown]
# > ⭐ Also try: `@dataclass` vs `BaseModel`. A dataclass gives you `__init__` and `__repr__` for
# > free but **does not validate** (`DeviceDC(mgmt_ip="n/a")` is accepted). Use dataclasses for
# > internal data you trust, Pydantic at every boundary (files, APIs, LLM output).
#
# ## Wrap-up
#
# - A class bundles data (attributes) and behaviour (methods); `fit()` stores learned state on `self`.
# - Inheritance: a base class owns the shared machinery (`run`), subclasses fill in one method (`probe`).
# - Decorators wrap any function: timing, retries, audit logging, tool registration. Use `functools.wraps`.
# - Pydantic validates untrusted input and produces the JSON schema LLMs use for structured output.
#
# **Next (1.7):** put it all together in a real package with a command-line interface, the *Ops Toolkit*.
