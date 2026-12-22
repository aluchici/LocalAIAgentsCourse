# %% [markdown]
# # 1.3 Functions and modules
#
# **Day 1 · 50 min** — demo 12 · guided 23 · independent 10 · wrap-up 5
#
# **You will:** turn the snippets from 1.1 and 1.2 into documented, typed **functions**, move
# them into your own **package** `my_toolkit`, and prove they work with **pytest**.
#
# **Running project:** `my_toolkit` is the seed of the *Ops Toolkit* (1.7). On Day 2 an AI agent
# will call functions like these as *tools*, and the **name, type hints and docstring** you write
# today are literally the text the model reads to decide which tool to call and with which arguments.
#
# > Exercises marked ⭐ are stretch goals for faster participants. Run cells with **Shift+Enter**.

# %%
import csv
import sys
from datetime import date
from pathlib import Path

from labkit import DATA_DIR, check

with open(DATA_DIR / "inventory" / "inventory.csv") as f:
    devices = list(csv.DictReader(f))
LAB_TODAY = date(2026, 10, 19)
print(len(devices), "devices loaded; working folder:", Path.cwd().name)

# %% [markdown]
# ## 1. Demo: anatomy of a function (instructor, 4 min)
#
# `def name(parameters) -> return_type:` then an indented body. The first string in the body is
# the **docstring**. Type hints (`name: str`, `-> str`) are not enforced by Python, but editors,
# linters, Pydantic (1.6) and LLM frameworks (Day 2) all read them.

# %%
def normalize_hostname(name: str) -> str:
    """Return a hostname trimmed and lower-cased, e.g. '  DC1-CORE-01 ' -> 'dc1-core-01'."""
    return name.strip().lower()


def patch_age(device: dict, today: date = LAB_TODAY) -> int:
    """Days since the device was last patched (today defaults to the lab date)."""
    return (today - date.fromisoformat(device["last_patched"])).days


print(normalize_hostname("  BR03-RTR-01 "))
print(patch_age(devices[0]))                              # uses the default for `today`
print(patch_age(devices[0], today=date(2026, 12, 31)))    # keyword argument: clear at the call site
help(patch_age)

# %% [markdown]
# ## 2. Demo: pure functions vs side effects (instructor, 4 min)
#
# A **pure** function only computes a result from its inputs: same input, same output, nothing else
# touched. Those are trivial to test and safe for an agent to call. A function with **side effects**
# (prints, writes files, changes a device, opens a ticket) needs more care: on Day 2 those are the
# tools that require human approval and audit logging.
#
# Two Python traps worth knowing now:
# - a function without `return` returns `None`;
# - never use a mutable default (`def f(x, seen=[])`): the same list is shared by every call. Use `None`.

# %%
def device_line(device: dict) -> str:                        # pure: returns a string
    """One-line summary of a device."""
    return f"{device['hostname']:<14} {device['criticality']:<8} patched {patch_age(device):>3} d ago"


def print_devices(devices: list[dict], limit: int = 3) -> None:   # side effect: prints
    """Print a short listing of the first `limit` devices."""
    for d in devices[:limit]:
        print(device_line(d))


result = print_devices(devices)
print("print_devices returned:", result)


def remember(host: str, seen: list | None = None) -> list:
    """Add host to a list of seen hosts (the safe way to have an 'empty list' default)."""
    if seen is None:
        seen = []
    seen.append(host)
    return seen


print(remember("a"), remember("b"))     # ['a'] ['b']: each call gets its own list

# %% [markdown]
# ## 3. Demo: your docstring is the tool description (instructor, 4 min)
#
# Python keeps the signature and docstring at runtime. Day 2 frameworks (LangChain, MCP) turn them
# into a JSON "tool schema" for the model. A vague docstring means the model calls the wrong tool,
# or invents arguments. Write docstrings for a colleague who has never seen the code.

# %%
import inspect

print(inspect.signature(patch_age))
print(patch_age.__doc__)

# Roughly what an LLM is shown for this function on Day 2:
{"name": patch_age.__name__,
 "description": patch_age.__doc__,
 "parameters": {name: str(p.annotation) for name, p in inspect.signature(patch_age).parameters.items()}}

# %% [markdown]
# ## 4. Guided exercises (23 min)
#
# ### Exercise 1 — `parse_hostname` (5 min)
#
# Hostnames follow `site-role-NN` (`br03-rtr-01`) or `site-srv-app-NN` (`dc2-srv-db-11`).
# Return a dict `{"site", "role", "app", "num"}` (`app` is `None` for 3-part names, `num` is an `int`),
# or `None` if the name does not follow the convention. Normalise the input first: **reuse**
# `normalize_hostname`, don't copy its code.
#
# Write a proper docstring: say what comes back when the name is invalid.

# %%
def parse_hostname(name: str) -> dict | None:
    """Split a lab hostname into site, role, optional app and unit number.

    Returns None if the name does not follow site-role-NN or site-role-app-NN.
    """
    ### BEGIN SOLUTION
    parts = normalize_hostname(name).split("-")
    if len(parts) == 3:
        site, role, num = parts
        app = None
    elif len(parts) == 4:
        site, role, app, num = parts
    else:
        return None
    if not num.isdigit():
        return None
    return {"site": site, "role": role, "app": app, "num": int(num)}
    ### END SOLUTION


print(parse_hostname(" DC2-SRV-DB-11"))
check(parse_hostname(" DC2-SRV-DB-11") == {"site": "dc2", "role": "srv", "app": "db", "num": 11}, "server name")
check(parse_hostname("br03-rtr-01") == {"site": "br03", "role": "rtr", "app": None, "num": 1}, "router name")
check(parse_hostname("printer") is None and parse_hostname("dc1-core-xx") is None, "invalid names give None",
      hint="check len(parts) and num.isdigit()")

# %% [markdown]
# ### Exercise 2 — `count_by` (4 min)
#
# In 1.2 you wrote the counting loop twice (per role, per site). Write it **once**, with the field
# name as a parameter. Sort the result by count, largest first (dicts keep insertion order).

# %%
def count_by(devices: list[dict], key: str) -> dict[str, int]:
    """Count devices per value of `key` (e.g. key='site'), largest group first."""
    ### BEGIN SOLUTION
    counts = {}
    for d in devices:
        counts[d[key]] = counts.get(d[key], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
    ### END SOLUTION


print(count_by(devices, "vendor"))
roles = count_by(devices, "role") or {}
check(roles.get("server") == 170 and list(roles)[0] == "server", "count_by role")
check(count_by(devices, "environment") == {"prod": 192, "uat": 27, "dev": 21}, "count_by environment")

# %% [markdown]
# ### Exercise 3 — `find_devices(devices, **criteria)` (5 min)
#
# `**criteria` collects any keyword arguments into a dict:
# `find_devices(devices, site="br01", role="router")` gives `criteria == {"site": "br01", "role": "router"}`.
# Return the devices where **every** criterion matches. `all(...)` over a generator is handy here.
# (An agent on Day 2 will call exactly this kind of flexible filter.)

# %%
def find_devices(devices: list[dict], **criteria: str) -> list[dict]:
    """Return devices whose fields equal all given criteria, e.g. site='dc1', role='core'.

    With no criteria, every device is returned. Values are compared as strings.
    """
    ### BEGIN SOLUTION
    return [d for d in devices if all(d.get(field) == value for field, value in criteria.items())]
    ### END SOLUTION


print([d["hostname"] for d in find_devices(devices, site="dc1", role="core") or []])
check(len(find_devices(devices, site="br01", role="server") or []) == 5, "two criteria")
check(len(find_devices(devices, pci_scope="True", criticality="critical") or []) == 6, "PCI + critical",
      hint="CSV values are strings: pci_scope='True'")
check(len(find_devices(devices) or []) == 240, "no criteria returns everything")

# %% [markdown]
# ## 5. Demo: a module is a file, a package is a folder (instructor, 3 min)
#
# Functions that live in a notebook die with the notebook. We now create a real package next to
# this notebook:
#
# ```
# workspace/
# ├── conftest.py          # tells pytest where to find my_toolkit
# ├── my_toolkit/
# │   ├── __init__.py      # makes the folder a package
# │   ├── netutils.py      # hostnames and IPs
# │   └── inventory.py     # loading, counting, filtering
# └── tests/
#     └── test_netutils.py
# ```
#
# A cell starting with `%%writefile path` writes its content to that file (and **overwrites** it
# every time you run it, so re-running is safe).

# %%
Path("workspace/my_toolkit").mkdir(parents=True, exist_ok=True)
Path("workspace/tests").mkdir(parents=True, exist_ok=True)

# %%
%%writefile workspace/my_toolkit/__init__.py
"""my_toolkit: helpers for network inventory work (course module 1.3)."""

# %% [markdown]
# ### Exercise 4 — Move your functions into the package (5 min)
#
# Complete the two files below by pasting the bodies you wrote above (and `is_valid_ip` from 1.1).
# Copy-paste is the normal first step of a refactoring; the tests will tell you if you broke something.

# %%
%%writefile workspace/my_toolkit/netutils.py
"""Hostname and IP helpers."""
import ipaddress


def normalize_hostname(name: str) -> str:
    """Return a hostname trimmed and lower-cased, e.g. '  DC1-CORE-01 ' -> 'dc1-core-01'."""
    return name.strip().lower()


def is_valid_ip(text: str) -> bool:
    """True if text (surrounding spaces allowed) is a valid IPv4 or IPv6 address."""
    ### BEGIN SOLUTION
    try:
        ipaddress.ip_address(text.strip())
        return True
    except ValueError:
        return False
    ### END SOLUTION


def parse_hostname(name: str) -> dict | None:
    """Split a lab hostname into site, role, optional app and unit number.

    Returns None if the name does not follow site-role-NN or site-role-app-NN.
    """
    ### BEGIN SOLUTION
    parts = normalize_hostname(name).split("-")
    if len(parts) == 3:
        site, role, num = parts
        app = None
    elif len(parts) == 4:
        site, role, app, num = parts
    else:
        return None
    if not num.isdigit():
        return None
    return {"site": site, "role": role, "app": app, "num": int(num)}
    ### END SOLUTION

# %%
%%writefile workspace/my_toolkit/inventory.py
"""Load, count and filter the device inventory."""
import csv
from pathlib import Path

from .netutils import normalize_hostname     # the dot means "from this package"


def load_devices(path: str | Path) -> list[dict]:
    """Read an inventory CSV into a list of dicts, with hostnames normalised."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["hostname"] = normalize_hostname(row["hostname"])
    return rows


def count_by(devices: list[dict], key: str) -> dict[str, int]:
    """Count devices per value of `key` (e.g. key='site'), largest group first."""
    ### BEGIN SOLUTION
    counts = {}
    for d in devices:
        counts[d[key]] = counts.get(d[key], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
    ### END SOLUTION


def find_devices(devices: list[dict], **criteria: str) -> list[dict]:
    """Return devices whose fields equal all given criteria, e.g. site='dc1', role='core'.

    With no criteria, every device is returned. Values are compared as strings.
    """
    ### BEGIN SOLUTION
    return [d for d in devices if all(d.get(field) == value for field, value in criteria.items())]
    ### END SOLUTION

# %% [markdown]
# Now import it. Python looks for modules in the folders listed in `sys.path`, so we add `workspace/`.
# Python also **caches** imports: after you edit a file, `importlib.reload(...)` loads the new version
# (reload `netutils` before `inventory`, because `inventory` imports from it).

# %%
import importlib

workspace = str(Path("workspace").resolve())
if workspace not in sys.path:
    sys.path.insert(0, workspace)

import my_toolkit.inventory
import my_toolkit.netutils

importlib.reload(my_toolkit.netutils)
importlib.reload(my_toolkit.inventory)

from my_toolkit.inventory import count_by, find_devices, load_devices
from my_toolkit.netutils import is_valid_ip, parse_hostname

inv = load_devices(DATA_DIR / "inventory" / "inventory.csv")
print(my_toolkit.inventory.__file__)
check((count_by(inv, "site") or {}).get("dc1") == 90, "my_toolkit.inventory.count_by works")
check(len(find_devices(inv, role="firewall") or []) == 10, "my_toolkit.inventory.find_devices works")
check((parse_hostname("DC1-SRV-WEB-06") or {}).get("app") == "web" and is_valid_ip(" 10.1.1.1 ")
      and not is_valid_ip("10.10.0.300"), "my_toolkit.netutils works")

# %% [markdown]
# ## 6. Demo → Exercise 5: test it with pytest (5 min)
#
# `pytest` runs every function named `test_*` in files named `test_*.py`; a plain `assert` is the check.
# `@pytest.mark.parametrize` runs one test with many inputs, so each edge case is one line.
# The empty `conftest.py` in `workspace/` makes pytest put that folder on `sys.path`.
#
# **Your part:** at the `TODO` in the `parse_hostname` table, add at least **two more cases**:
# one valid 4-part server name and one invalid name you have seen in a real CMDB (end each with a comma).

# %%
%%writefile workspace/conftest.py
# pytest adds the folder holding this file to sys.path, so tests can `import my_toolkit`.

# %% [solution-only]
%%writefile workspace/tests/test_netutils.py
import pytest

from my_toolkit.netutils import is_valid_ip, normalize_hostname, parse_hostname


def test_normalize_hostname():
    assert normalize_hostname("  DC1-CORE-01 \n") == "dc1-core-01"


@pytest.mark.parametrize("text, expected", [
    ("10.10.0.1", True),
    (" 10.10.0.1 ", True),
    ("10.10.0.300", False),
    ("n/a", False),
])
def test_is_valid_ip(text, expected):
    assert is_valid_ip(text) is expected


@pytest.mark.parametrize("name, expected", [
    ("br03-rtr-01", {"site": "br03", "role": "rtr", "app": None, "num": 1}),
    ("not-a-host", None),
    (" DC2-SRV-DB-11 ", {"site": "dc2", "role": "srv", "app": "db", "num": 11}),
    ("dc1-core-xx", None),
    ("", None),
])
def test_parse_hostname(name, expected):
    assert parse_hostname(name) == expected

# %% [starter-only]
%%writefile workspace/tests/test_netutils.py
import pytest

from my_toolkit.netutils import is_valid_ip, normalize_hostname, parse_hostname


def test_normalize_hostname():
    assert normalize_hostname("  DC1-CORE-01 \n") == "dc1-core-01"


@pytest.mark.parametrize("text, expected", [
    ("10.10.0.1", True),
    (" 10.10.0.1 ", True),
    ("10.10.0.300", False),
    ("n/a", False),
])
def test_is_valid_ip(text, expected):
    assert is_valid_ip(text) is expected


@pytest.mark.parametrize("name, expected", [
    ("br03-rtr-01", {"site": "br03", "role": "rtr", "app": None, "num": 1}),
    ("not-a-host", None),
    # TODO: add at least two more cases here, each ending with a comma, e.g.
    # ("some-name-here", {...} or None),
])
def test_parse_hostname(name, expected):
    assert parse_hostname(name) == expected

# %%
!{sys.executable} -m pytest workspace/tests -q

# %% [markdown]
# Notebooks don't stop when a shell command fails, so for the check we run pytest from Python and
# look at its exit code (0 = all tests passed).

# %%
import subprocess


def run_pytest(path: str = "workspace/tests") -> subprocess.CompletedProcess:
    """Run pytest on `path` quietly and return the finished process (returncode 0 = all passed)."""
    return subprocess.run([sys.executable, "-m", "pytest", path, "-q", "-p", "no:cacheprovider"],
                          capture_output=True, text=True)


result = run_pytest()
print(result.stdout[-300:])
check(result.returncode == 0, "all tests pass", hint="read the pytest output above: it shows the failing case")
collected = subprocess.run([sys.executable, "-m", "pytest", "workspace/tests/test_netutils.py", "--collect-only", "-q",
                            "-p", "no:cacheprovider"], capture_output=True, text=True).stdout
check(collected.count("test_parse_hostname[") >= 4, "you added at least two cases to the parse_hostname table",
      hint="add e.g. (\"dc2-srv-db-11\", {...}) and (\"dc1-core-xx\", None)")

# %% [markdown]
# ## 7. Independent exercise (10 min) — a `patching` module with tests
#
# Turn Exercise 2 of module 1.2 (*critical devices not patched for 90+ days*) into a reusable,
# tested function in a new module `workspace/my_toolkit/patching.py`:
#
# - `overdue_devices(devices, days=90, min_criticality="critical", today=LAB_TODAY)` returns a list of
#   `(hostname, age_in_days)` tuples for devices patched at least `days` ago **and** at least
#   `min_criticality` (order: low < medium < high < critical), most overdue first.
# - Give it type hints and a docstring an agent could act on (what are the allowed criticality values?).
# - In `workspace/tests/test_patching.py` one test is given; write **at least two more** using the tiny
#   hand-made device list (pure functions don't need real data!), e.g. "a high device is excluded with
#   the default" and "results are sorted most overdue first".

# %%
%%writefile workspace/my_toolkit/patching.py
"""Patch compliance helpers."""
from datetime import date

LAB_TODAY = date(2026, 10, 19)
CRIT_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


def overdue_devices(devices: list[dict], days: int = 90, min_criticality: str = "critical",
                    today: date = LAB_TODAY) -> list[tuple[str, int]]:
    # TODO: replace this comment with a docstring an agent could act on
    ### BEGIN SOLUTION
    """List devices not patched for at least `days` days, most overdue first.

    Only devices with criticality >= min_criticality are included; allowed values are
    'low', 'medium', 'high', 'critical'. Returns (hostname, days_since_patch) tuples.
    """
    out = []
    for d in devices:
        age = (today - date.fromisoformat(d["last_patched"])).days
        if age >= days and CRIT_RANK[d["criticality"]] >= CRIT_RANK[min_criticality]:
            out.append((d["hostname"], age))
    return sorted(out, key=lambda t: t[1], reverse=True)
    ### END SOLUTION

# %%
%%writefile workspace/tests/test_patching.py
from datetime import date

from my_toolkit.patching import overdue_devices

FAKE = [
    {"hostname": "a-rtr-01", "criticality": "critical", "last_patched": "2026-01-01"},
    {"hostname": "b-rtr-01", "criticality": "critical", "last_patched": "2026-10-01"},
    {"hostname": "c-rtr-01", "criticality": "high", "last_patched": "2025-01-01"},
    {"hostname": "d-rtr-01", "criticality": "critical", "last_patched": "2025-06-01"},
]
TODAY = date(2026, 10, 19)


def test_recently_patched_is_excluded():
    hosts = [h for h, _ in overdue_devices(FAKE, today=TODAY)]
    assert "b-rtr-01" not in hosts


### BEGIN SOLUTION
def test_default_only_critical_and_old():
    hosts = [h for h, _ in overdue_devices(FAKE, today=TODAY)]
    assert set(hosts) == {"a-rtr-01", "d-rtr-01"}


def test_sorted_most_overdue_first():
    result = overdue_devices(FAKE, today=TODAY)
    assert result[0][0] == "d-rtr-01"
    assert [age for _, age in result] == sorted([age for _, age in result], reverse=True)


def test_min_criticality_high_includes_high():
    hosts = [h for h, _ in overdue_devices(FAKE, min_criticality="high", today=TODAY)]
    assert "c-rtr-01" in hosts
### END SOLUTION

# %%
import my_toolkit.patching

importlib.reload(my_toolkit.patching)
from my_toolkit.patching import overdue_devices

overdue = overdue_devices(inv) or []
print(overdue[:3])
check(len(overdue) == 13 and overdue[0] == ("dc2-srv-db-39", 455), "defaults: 13 critical")
check(len(overdue_devices(inv, days=180, min_criticality="high") or []) == 13, "days=180, min_criticality='high'",
      hint="compare ranks with CRIT_RANK, not the strings ('high' < 'low' alphabetically!)")
check(bool(overdue_devices.__doc__)
      and inspect.signature(overdue_devices).return_annotation is not inspect.Signature.empty,
      "overdue_devices has a docstring and a return type hint")
tests_text = Path("workspace/tests/test_patching.py").read_text()
check(tests_text.count("def test_") >= 3 and tests_text.count("assert") >= 3, "at least two more tests with asserts")
result = run_pytest()
print(result.stdout[-300:])
check(result.returncode == 0, "the whole test suite passes")

# %% [markdown]
# ## ⭐ Stretch — generate a tool description from any function
#
# Write `describe_tool(func)` that returns what an agent framework would send to an LLM:
#
# ```python
# {"name": "overdue_devices",
#  "description": "<first line of the docstring>",
#  "parameters": {"devices": {"type": "list[dict]", "required": True},
#                 "days": {"type": "int", "required": False, "default": 90}, ...}}
# ```
#
# Hints: `inspect.signature(func).parameters` maps names to `Parameter` objects with `.annotation`
# and `.default` (`inspect.Parameter.empty` when there is none); a plain type such as `int` has a
# `__name__`, a generic such as `list[dict]` prints nicely with `str()`. Skip `**kwargs` parameters.
# Then look at the output for each `my_toolkit` function: would *you* know when to call it?

# %%
def describe_tool(func) -> dict:
    """Build an LLM-style tool description (name, docstring summary, typed parameters) for func."""
    ### BEGIN SOLUTION
    params = {}
    for name, p in inspect.signature(func).parameters.items():
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        ann = p.annotation
        info = {"type": ann.__name__ if isinstance(ann, type) else str(ann),
                "required": p.default is inspect.Parameter.empty}
        if not info["required"]:
            info["default"] = p.default
        params[name] = info
    doc = (func.__doc__ or "").strip()
    return {"name": func.__name__, "description": doc.splitlines()[0] if doc else "", "parameters": params}
    ### END SOLUTION


for fn in (overdue_devices, count_by, parse_hostname):
    print(describe_tool(fn))

spec = describe_tool(overdue_devices) or {"name": None, "parameters": {}}
check(spec.get("parameters") and spec["name"] == "overdue_devices" and spec["description"].strip() != "", "name and description")
check(spec["parameters"]["devices"]["required"] and not spec["parameters"]["days"]["required"]
      and spec["parameters"]["days"]["default"] == 90 and spec["parameters"]["days"]["type"] == "int",
      "parameters with types and defaults")
check(list(describe_tool(find_devices)["parameters"]) == ["devices"], "**criteria is skipped")

# %% [markdown]
# ## Wrap-up
#
# - A good function: one job, clear name, type hints, a docstring that says what comes back (and when `None`).
# - Prefer **pure** functions; isolate side effects (printing, writing, changing devices) in few, obvious places.
# - Module = file, package = folder with `__init__.py`; `sys.path` decides what is importable; `importlib.reload` after edits.
# - `pytest` + `parametrize` turns every edge case you meet in production into one line of protection.
#
# **Next (1.4):** real files: CSV, JSON, YAML, and parsing logs with regular expressions.
