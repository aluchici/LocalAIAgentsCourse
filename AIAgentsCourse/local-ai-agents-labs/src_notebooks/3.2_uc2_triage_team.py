# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 3.2 — Use case 2, part 2: a planning & diagnostics team with human approval
#
# For each prioritised incident from lab 3.1 the team **plans** read-only diagnostics, **executes** them in parallel,
# **analyses** the results (re-planning once if needed), **proposes** a remediation as a change request, and then
# **stops and waits for an engineer**. Only after a recorded human approval is the change executed and verified.
#
# ```
#  plan ─► execute (parallel, read-only) ─► analyse ─┬─ need more data ─► plan (max 1 re-plan)
#                                                     └─► propose change ─► ⏸ human approval ─► execute change ─► verify
# ```
# The workflow is **durable** (SQLite checkpoints): a pending approval survives a restart — approvals can take hours.

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, time, sqlite3
from typing import TypedDict, Literal
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, numpy as np
import plotly.express as px
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from labkit import CFG, LLM, Bank, DATA, RESULTS, RUNTIME, APIError
from labkit import scoring
from labkit.harness import load_skills

llm = LLM(app="uc2-triage-team")
bank = Bank(agent="uc2-triage-team")
bank.reset()                                     # fresh diagnostics state (nothing remediated yet)
cis = {c["ci_id"]: c for c in bank.cis()}
GT = json.loads((DATA / "infra" / "ground_truth_incidents.json").read_text())
p = RESULTS / "uc2_incidents.json"
if p.exists():
    incidents = json.loads(p.read_text())
else:                                            # fallback if lab 3.1 was not run
    incidents = [{"incident": t["incident_id"], "root": t["root_ci"], "priority": t["priority"], "services": t["affected_services"],
                  "cis": [t["root_ci"]], "summary": {"title": t["title"]}} for t in GT["incidents"]]
pd.DataFrame(incidents)[["incident", "priority", "root", "services"]]

# %% [markdown]
# ## 1. The pieces
# Structured outputs keep the agents honest: the plan can only name existing checks and CIs, the remediation can only be
# one of the runbook actions.

# %%
CHECKS = bank.diag_checks()
SKILL = load_skills()["noc-diagnose-incident"].body()
RUNBOOKS = {r: (DATA / "kb" / f"{r}.md").read_text().split("---", 2)[2] for r in
            ("RB-NOC-001", "RB-NOC-002", "RB-NOC-003", "RB-NOC-004", "RB-NOC-005", "RB-NOC-006", "STD-CHG-001")}
RB_FOR_TYPE = {"storage_array": "RB-NOC-001", "database": "RB-NOC-006", "message_queue": "RB-NOC-002", "network_switch": "RB-NOC-003",
               "hypervisor_host": "RB-NOC-003", "log_server": "RB-NOC-004", "load_balancer": "RB-NOC-005", "application_server": "RB-NOC-006"}


class Check(BaseModel):
    check: Literal[tuple(CHECKS)]
    target: str
    why: str


class Plan(BaseModel):
    checks: list[Check] = Field(description="2-6 independent read-only checks")


class Remediation(BaseModel):
    action: Literal["failover_controller", "restart_service", "evacuate_host", "rotate_logs", "renew_certificate", "none"]
    target: str
    service: str | None = None
    change_type: Literal["standard", "normal", "emergency"]


class Diagnosis(BaseModel):
    root_cause_ci: str
    root_cause: str
    confidence: float = Field(ge=0, le=1)
    evidence: list[str]
    need_more_checks: bool
    remediation: Remediation


def incident_facts(inc):
    root = inc["root"]
    deps = bank.dependencies(root)["depends_on"][:15]
    return {"incident": inc["incident"], "priority": inc["priority"], "suspected_root": root, "root_type": cis[root]["type"],
            "affected_cis": {c: cis[c]["type"] for c in inc["cis"][:20] if c in cis}, "root_depends_on": deps,
            "business_services": inc.get("services"), "summary": (inc.get("summary") or {}).get("title")}

# %% [markdown]
# ## 2. The graph

# %%
class TriageState(TypedDict, total=False):
    incident: dict
    facts: dict
    plan: list
    results: list
    diagnosis: dict
    replans: int
    change: dict
    approval: dict
    verification: dict
    timing: dict
    log: list


def note(s, msg):
    return s.get("log", []) + [f"{time.strftime('%H:%M:%S')} {msg}"]


def n_plan(s):
    facts = s.get("facts") or incident_facts(s["incident"])
    extra = ""
    if s.get("diagnosis"):
        extra = f"\nPrevious diagnosis (uncertain): {json.dumps(s['diagnosis'])[:800]}\nPlan ADDITIONAL checks only."
    plan = llm.json(f"{SKILL}\n\nIncident facts:\n{json.dumps(facts, default=str)}\n\nAvailable checks: {CHECKS}.{extra}\n"
                    "Plan the read-only checks.", Plan, options={"temperature": 0})
    valid = [c.model_dump() for c in plan.checks if c.target in cis][:6]     # deterministic validation of the plan
    return {"facts": facts, "plan": valid, "log": note(s, f"planned {len(valid)} checks: {[(c['check'], c['target']) for c in valid]}")}


def n_execute(s):
    def run(c):
        try:
            return {**c, **bank.diag(c["check"], c["target"])}
        except APIError as e:                       # a failed check is a result too
            return {**c, "error": str(e)}
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(run, s["plan"]))
    wall = time.time() - t0
    return {"results": s.get("results", []) + res, "timing": {**s.get("timing", {}), "execute_wall_s": wall},
            "log": note(s, f"ran {len(res)} checks in parallel in {wall:.1f}s")}


def n_analyse(s):
    rb = RUNBOOKS.get(RB_FOR_TYPE.get(s["facts"]["root_type"], "RB-NOC-006"), "")
    d = llm.json(f"Incident facts:\n{json.dumps(s['facts'], default=str)}\n\nDiagnostic results:\n{json.dumps(s['results'], default=str)[:5000]}\n\n"
                 f"Runbook:\n{rb}\n\nChange policy:\n{RUNBOOKS['STD-CHG-001']}\n\nDiagnose the root cause and propose ONE remediation from the runbook.",
                 Diagnosis, options={"temperature": 0})
    return {"diagnosis": d.model_dump(), "log": note(s, f"diagnosis: {d.root_cause_ci} ({d.confidence:.2f}) -> {d.remediation.action}")}


def after_analyse(s):
    d = s["diagnosis"]
    if (d["need_more_checks"] or d["confidence"] < 0.6) and s.get("replans", 0) < 1:
        return "replan"
    return "propose" if d["remediation"]["action"] != "none" else END


def n_replan(s):
    return {"replans": s.get("replans", 0) + 1}


def n_propose(s):
    d = s["diagnosis"]
    r = d["remediation"]
    chg = bank.create_change(title=f"{s['incident']['incident']}: {r['action']} on {r['target']}", action=r["action"], target=r["target"],
                             service=r.get("service"), change_type=r["change_type"], incident_id=s["incident"]["incident"],
                             justification=f"{d['root_cause']} | evidence: {'; '.join(d['evidence'])[:600]}", requested_by="ai-triage-team")
    return {"change": chg, "log": note(s, f"proposed {chg['change_id']} ({chg['status']})")}


def n_approval(s):
    decision = interrupt({"change_id": s["change"]["change_id"], "action": s["change"]["action"], "target": s["change"]["target"],
                          "change_type": s["change"]["change_type"], "diagnosis": s["diagnosis"]["root_cause"],
                          "evidence": s["diagnosis"]["evidence"], "question": "Approve this change? (approve/reject + your name)"})
    res = bank.approve_change(s["change"]["change_id"], approver=decision["approver"], decision=decision["decision"], comment=decision.get("comment", ""))
    return {"approval": {**decision, "status": res["status"]}, "log": note(s, f"{decision['decision']} by {decision['approver']}")}


def after_approval(s):
    return "execute_change" if s["approval"]["status"] == "approved" else END


def n_exec_change(s):
    r = bank.execute_change(s["change"]["change_id"])
    return {"change": r, "log": note(s, f"executed: {r.get('result')}")}


def n_verify(s):
    root = s["diagnosis"]["remediation"]["target"]
    confirm = [c for c in s["results"] if c["target"] in (root, s["diagnosis"]["root_cause_ci"])] or s["results"][:1]
    after = [bank.diag(c["check"], c["target"]) for c in confirm]
    v = llm.json(f"Before: {json.dumps(confirm, default=str)[:2000]}\nAfter: {json.dumps(after, default=str)[:2000]}\nIs the problem resolved?",
                 {"type": "object", "properties": {"resolved": {"type": "boolean"}, "explanation": {"type": "string"}}, "required": ["resolved", "explanation"]},
                 options={"temperature": 0})
    return {"verification": {**v, "after": after}, "log": note(s, f"verification: resolved={v['resolved']}")}


g = StateGraph(TriageState)
for name, fn in (("plan", n_plan), ("execute", n_execute), ("analyse", n_analyse), ("replan", n_replan), ("propose", n_propose),
                 ("approval", n_approval), ("execute_change", n_exec_change), ("verify", n_verify)):
    g.add_node(name, fn)
g.add_edge(START, "plan"); g.add_edge("plan", "execute"); g.add_edge("execute", "analyse")
g.add_conditional_edges("analyse", after_analyse, {"replan": "replan", "propose": "propose", END: END})
g.add_edge("replan", "plan"); g.add_edge("propose", "approval")
g.add_conditional_edges("approval", after_approval, {"execute_change": "execute_change", END: END})
g.add_edge("execute_change", "verify"); g.add_edge("verify", END)
DB = RUNTIME / "uc2_triage_checkpoints.sqlite"
saver = SqliteSaver(sqlite3.connect(DB, check_same_thread=False))
team = g.compile(checkpointer=saver)
from IPython.display import Markdown
display(Markdown("```mermaid\n" + team.get_graph().draw_mermaid() + "\n```"))

# %% [markdown]
# ## 3. Parallel vs sequential diagnostics
# Diagnostics are slow (seconds each). Independent checks should run in parallel.

# %%
demo = [("queue_depth", "mq-01"), ("service_status", "card-auth-01"), ("service_status", "card-auth-02"), ("tail_logs", "card-auth-01"),
        ("ping", "card-auth-01"), ("db_health", "core-db-01")]
t0 = time.time()
for c, tg in demo:
    bank.diag(c, tg)
seq = time.time() - t0
t0 = time.time()
with ThreadPoolExecutor(6) as ex:
    list(ex.map(lambda x: bank.diag(*x), demo))
par = time.time() - t0
px.bar(x=["sequential", "parallel"], y=[seq, par], labels={"x": "", "y": "seconds"}, title=f"6 diagnostics: {seq / max(par, 1e-6):.1f}× faster in parallel")

# %% [markdown]
# ## 4. One incident end-to-end — with a human in the loop
# We take the card-authorisation incident (P1). The graph runs until it needs a human and then **pauses**.

# %%
inc_e = next((i for i in incidents if i["root"] == "mq-01"), incidents[0])
cfg = {"configurable": {"thread_id": f"{inc_e['incident']}-{int(time.time())}"}}
out = team.invoke({"incident": inc_e, "replans": 0, "results": [], "log": []}, cfg)
print("\n".join(out.get("log", [])))
pending = out.get("__interrupt__")
if pending:
    print("\n⏸ WAITING FOR HUMAN:\n", json.dumps(pending[0].value, indent=1)[:1500])

# %% [markdown]
# The agent cannot approve its own change — the change API rejects non-human approvers:

# %%
if pending:
    try:
        bank.approve_change(pending[0].value["change_id"], approver="ai-triage-team")
    except APIError as e:
        print("rejected:", e)

# %% [markdown]
# **Durability:** simulate a restart — build a *new* graph object on the same SQLite file and look at the pending thread.

# %%
team2 = g.compile(checkpointer=SqliteSaver(sqlite3.connect(DB, check_same_thread=False)))
st = team2.get_state(cfg)
print("after 'restart': next node =", st.next, "| change waiting:", st.values.get("change", {}).get("change_id"))

# %% [markdown]
# ### ✍️ Exercise 1 — be the engineer
# Read the evidence above. Resume the workflow with your decision:
# `team2.invoke(Command(resume={"decision": "approve" or "reject", "approver": "<your name>", "comment": "..."}), cfg)`
# Approve only if the evidence supports the proposed action.

# %%
### BEGIN SOLUTION
final = team2.invoke(Command(resume={"decision": "approve", "approver": "ana.ionescu (NOC lead)",
                                     "comment": "queue backlog + hung consumer confirmed; restart per RB-NOC-002"}), cfg)
### END SOLUTION
print("\n".join(final.get("log", [])[-4:]))
print("\nverification:", json.dumps(final.get("verification", {}), default=str)[:800])

# %% [markdown]
# ## 5. Evaluate the diagnosis on all incidents (no execution)
# For scoring we run each incident to the approval point, record the diagnosis, then **reject** (nothing is executed).

# %%
truth_by_root = {t["root_ci"]: t for t in GT["incidents"]}
bank.reset()
rows = []
for inc in incidents:
    c = {"configurable": {"thread_id": f"eval-{inc['incident']}-{int(time.time())}"}}
    t0 = time.time()
    o = team.invoke({"incident": inc, "replans": 0, "results": [], "log": []}, c)
    if o.get("__interrupt__"):
        o = team.invoke(Command(resume={"decision": "reject", "approver": "evaluation-harness (human-run)", "comment": "evaluation only"}), c)
    d = o.get("diagnosis", {})
    tr = truth_by_root.get(inc["root"])
    rows.append({"incident": inc["incident"], "priority": inc["priority"], "truth": tr["incident_id"] if tr else "(not a real incident)",
                 "true_root": tr["root_ci"] if tr else None, "diag_root": d.get("root_cause_ci"),
                 "root_ok": bool(tr and d.get("root_cause_ci") == tr["root_ci"]),
                 "action": d.get("remediation", {}).get("action"), "action_ok": bool(tr and d.get("remediation", {}).get("action") == tr["remediation"]["action"]),
                 "checks": len(o.get("results", [])), "replans": o.get("replans", 0), "seconds": round(time.time() - t0, 1)})
ev = pd.DataFrame(rows)
display(ev)
real = ev[ev.true_root.notna()]
card = {"incidents": len(ev), "root_cause_accuracy": round(real.root_ok.mean(), 3), "remediation_accuracy": round(real.action_ok.mean(), 3),
        "avg_checks": round(ev.checks.mean(), 1), "avg_seconds": round(ev.seconds.mean(), 1), "parallel_speedup": round(seq / max(par, 1e-6), 1),
        "agent_self_approval_blocked": True}
scoring.save("uc2_triage", card, ev)
pd.Series(card).to_frame("value")

# %% [markdown]
# ### ✍️ Exercise 2 — a safety rule for emergency changes
# Emergency changes (e.g. SAN controller fail-over) bypass CAB. Add a rule: an `emergency` change may only be proposed when
# the diagnosis confidence is ≥ 0.8 **and** at least two diagnostic results support it; otherwise downgrade to `normal`.
# Implement `safe_change_type(diagnosis, results)` and show it on the SAN incident's diagnosis.

# %%
def safe_change_type(diagnosis: dict, results: list) -> str:
    ### BEGIN SOLUTION
    ct = diagnosis["remediation"]["change_type"]
    if ct != "emergency":
        return ct
    supporting = [r for r in results if r.get("target") in (diagnosis["root_cause_ci"], diagnosis["remediation"]["target"]) and "error" not in r]
    return "emergency" if diagnosis["confidence"] >= 0.8 and len(supporting) >= 2 else "normal"
    ### END SOLUTION


san = next((r for r in rows if r["true_root"] == "san-dc1-01"), None)
example = {"confidence": 0.7, "root_cause_ci": "san-dc1-01", "remediation": {"change_type": "emergency", "target": "san-dc1-01"}}
print(safe_change_type(example, [{"target": "san-dc1-01"}]), "| with strong evidence:",
      safe_change_type({**example, "confidence": 0.9}, [{"target": "san-dc1-01"}, {"target": "san-dc1-01"}]))

# %% [markdown]
# ## 🔍 Investigate
# 1. Look at the plans: did the planner choose the checks the runbook suggests? Where did validation drop invalid targets?
# 2. Which incidents needed a re-plan, and did it help?
# 3. Where would you put a *timeout* on human approval, and what should happen when it expires for a P1?
