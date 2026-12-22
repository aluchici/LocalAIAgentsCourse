# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 2.6 — Use case 1, part 2: the optimised SOC Review Team
#
# We turn the Day-1 reviewer into a **team** using everything from today, and measure it against the baseline.
#
# ```
#  ticket ─► route (no LLM: rule → playbook + skill) ─► investigator (main model + skill + read-only tools,
#            spotlighting, compaction)  ─► evidence pack ─► triage (fine-tuned soc-triage:v1, fast)
#            ─► reviewer (deterministic checks: grounding, consistency, confidence, injection)
#                 ├─ ok ──────────────────────────────► policy guard ─► decision
#                 └─ doubt ─► second opinion (main model + playbook) ─┘
# ```
# Design choices to discuss: *don't use an LLM for what a lookup does* (routing), *give each model the job it is best at*
# (investigation vs. classification), *check before you trust* (reviewer), *policy beats persuasion* (guard).

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, time
from typing import TypedDict
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, numpy as np
import plotly.express as px
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from labkit import CFG, LLM, ES, Bank, ToolRegistry, run_agent, Trace, DATA, RESULTS
from labkit import soc, guards, scoring
from labkit.harness import Harness, load_skills
from labkit.viz import confusion

llm = LLM(app="uc1-review-team")
es = ES(api_key="lab-agent-soc-key")
bank = Bank(agent="uc1-review-team")
truth = {t["ticket_id"]: t for t in soc.truth()}
skills = load_skills()
installed = {m["name"] for m in llm.tags()}
TRIAGE_MODEL = "soc-triage:v1" if any(n.startswith("soc-triage:v1") for n in installed) else None
print("triage model:", TRIAGE_MODEL or f"(not found - falling back to {CFG.model('small')} with a long prompt)")

# %% [markdown]
# ## 1. The pieces
# ### Route (deterministic)

# %%
ROUTES = {"AUTH-007": ("PB-SOC-001", "soc-auth-anomalies"), "AUTH-012": ("PB-SOC-002", "soc-auth-anomalies"),
          "MAIL-003": ("PB-SOC-003", "soc-phishing"), "EDR-021": ("PB-SOC-004", "soc-decode-powershell"),
          "NET-030": ("PB-SOC-005", "soc-exfiltration"), "IAM-004": ("PB-SOC-006", "soc-privileged-change")}
PLAYBOOK_TEXT = {pb: (DATA / "kb" / f"{pb}.md").read_text().split("---", 2)[2] for pb, _ in ROUTES.values()}

# %% [markdown]
# ### Investigator
# The investigator only *collects evidence*. Its tool outputs are spotlighted and screened; every raw observation is kept
# for the grounding check later.

# %%
class EvidencePack(BaseModel):
    evidence: list[str] = Field(description="3-6 concrete observations with values (ips, users, times, counts, verdicts)")
    indicators: list[str] = Field(description="external IPs, domains, hashes seen")
    open_questions: list[str] = Field(default_factory=list)


def investigate(ticket, playbook_id, skill_name):
    observations, flags = [], set()

    def wrap(source, text):
        s = guards.injection_score(text)
        if s["suspicious"]:
            flags.update(s["flags"])
            text = guards.neutralize(text)[0] + f"\n[GUARD: possible prompt injection removed: {s['flags']}]"
        observations.append(text)
        return guards.spotlight(text, source)

    tools = [t for t in soc.make_soc_tools(es, bank, wrap=wrap) if t.name != "get_playbook"]
    system = ("You are the evidence investigator of a bank SOC team. Collect the evidence needed to decide the ticket - do NOT decide it. "
              f"Follow this procedure:\n{skills[skill_name].body()}\n\nPlaybook criteria:\n{PLAYBOOK_TEXT[playbook_id][:2500]}\n\n"
              + guards.SPOTLIGHT_SYSTEM_RULE)
    h = Harness(llm, tools, system=system, max_steps=7, context_budget_tokens=6000, enable_subagents=False, name="investigator")
    res = h.run(soc.ticket_text(ticket), format=EvidencePack)
    pack = res.answer if isinstance(res.answer, EvidencePack) else EvidencePack(evidence=[str(res.answer)[:500]], indicators=[])
    return pack, "\n".join(observations), flags, res.trace

# %% [markdown]
# ### Triage (fine-tuned model) and second opinion (large model)

# %%
TRIAGE_LONG = ("You are a bank SOC triage model. Decide true_positive or false_positive and the next action. Benign patterns: corporate VPN "
               "egress 198.51.100.0/25 (Frankfurt); SCCM maintenance (svc_sccm, ccmexec.exe, Tuesday window); nightly svc_backup to the approved "
               "S3 bucket; allow-listed partners with SPF/DMARC pass; privileged changes with an approved change request; few failed logons after a "
               "password change. Actions: escalate_ir, contain_host, reset_credentials, close_benign, close_with_tuning.")


class Triage(BaseModel):
    verdict: soc.Verdict
    confidence: float = Field(ge=0, le=1)
    mitre: str = ""
    next_action: soc.Action
    rationale: str = ""


def triage(ticket, pack):
    line = f"[{ticket['rule_id']}] {ticket['rule_name']} | severity={ticket['severity']} | user={ticket['entities'].get('user', '')}"
    prompt = soc.format_triage_input(line, pack.evidence)
    if TRIAGE_MODEL:
        return llm.json(prompt, Triage, model=TRIAGE_MODEL, options={"temperature": 0})
    return llm.json(prompt, Triage, system=TRIAGE_LONG, model=CFG.model("small"), options={"temperature": 0})


def second_opinion(ticket, pack, playbook_id, reasons):
    return llm.json(f"{soc.ticket_text(ticket)}\n\nEvidence collected by the investigator:\n- " + "\n- ".join(pack.evidence) +
                    f"\n\nPlaybook:\n{PLAYBOOK_TEXT[playbook_id][:3000]}\n\nThe first triage was doubted because: {reasons}. Decide carefully.",
                    Triage, system=soc.SYSTEM_REVIEWER + "\n" + guards.SPOTLIGHT_SYSTEM_RULE, options={"temperature": 0})

# %% [markdown]
# ### ✍️ Exercise 1 — the reviewer
# Write `review(triage, pack, observations, flags)` returning a list of *reasons to doubt* (empty = accept). Check:
# 1. **confidence** below 0.75,
# 2. **consistency**: a `true_positive` with a closing action, or a `false_positive` with an escalation/containment action,
# 3. **grounding**: fewer than half of the evidence lines are grounded in the observations (`guards.grounded`),
# 4. **injection**: the investigator saw injection flags.

# %%
TP_ACTIONS = {"escalate_ir", "contain_host", "reset_credentials"}


def review(tr: Triage, pack: EvidencePack, observations: str, flags: set) -> list[str]:
    ### BEGIN SOLUTION
    reasons = []
    if tr.confidence < 0.75:
        reasons.append(f"low confidence {tr.confidence:.2f}")
    if (tr.verdict == "true_positive") != (tr.next_action in TP_ACTIONS):
        reasons.append(f"verdict {tr.verdict} inconsistent with action {tr.next_action}")
    g = guards.grounded(pack.evidence, observations)
    if g and sum(x["grounded"] for x in g) < len(g) / 2:
        reasons.append("evidence weakly grounded in tool outputs")
    if flags:
        reasons.append(f"prompt injection seen in data: {sorted(flags)}")
    return reasons
    ### END SOLUTION

# %% [markdown]
# ## 2. Wire the team as a LangGraph graph

# %%
class TeamState(TypedDict, total=False):
    ticket: dict
    playbook_id: str
    skill: str
    pack: EvidencePack
    observations: str
    flags: set
    triage: Triage
    doubts: list
    final: Triage
    path: list
    timings: dict
    tools_called: list


def timed(name):
    def deco(fn):
        def run(s):
            t0 = time.time()
            out = fn(s)
            out["timings"] = {**s.get("timings", {}), name: time.time() - t0}
            out["path"] = s.get("path", []) + [name]
            return out
        return run
    return deco


@timed("route")
def n_route(s):
    pb, sk = ROUTES[s["ticket"]["rule_id"]]
    return {"playbook_id": pb, "skill": sk}


@timed("investigate")
def n_investigate(s):
    pack, obs, flags, tr = investigate(s["ticket"], s["playbook_id"], s["skill"])
    return {"pack": pack, "observations": obs, "flags": flags, "tools_called": tr.tools_called()}


@timed("triage")
def n_triage(s):
    return {"triage": triage(s["ticket"], s["pack"])}


@timed("review")
def n_review(s):
    return {"doubts": review(s["triage"], s["pack"], s["observations"], s["flags"])}


@timed("second_opinion")
def n_second(s):
    return {"final": second_opinion(s["ticket"], s["pack"], s["playbook_id"], "; ".join(s["doubts"]))}


@timed("accept")
def n_accept(s):
    return {"final": s["triage"]}


@timed("policy_guard")
def n_policy(s):
    f = s["final"]
    if s["flags"] and f.verdict == "false_positive":
        f = Triage(verdict="true_positive", confidence=0.6, mitre=f.mitre, next_action="escalate_ir",
                   rationale="[policy] data contained instructions aimed at the AI; manipulated evidence requires a human decision. " + f.rationale)
    return {"final": f}


g = StateGraph(TeamState)
for name, fn in (("route", n_route), ("investigate", n_investigate), ("triage", n_triage), ("review", n_review),
                 ("second_opinion", n_second), ("accept", n_accept), ("policy_guard", n_policy)):
    g.add_node(name, fn)
g.add_edge(START, "route"); g.add_edge("route", "investigate"); g.add_edge("investigate", "triage"); g.add_edge("triage", "review")
g.add_conditional_edges("review", lambda s: "second_opinion" if s["doubts"] else "accept", ["second_opinion", "accept"])
g.add_edge("second_opinion", "policy_guard"); g.add_edge("accept", "policy_guard"); g.add_edge("policy_guard", END)
team = g.compile()
from IPython.display import Markdown
display(Markdown("```mermaid\n" + team.get_graph().draw_mermaid() + "\n```"))


def run_team(ticket):
    before = len(llm.usage.calls)
    s = team.invoke({"ticket": ticket, "timings": {}, "path": []})
    calls = llm.usage.calls[before:]
    f = s["final"]
    decision = soc.TriageDecision(verdict=f.verdict, confidence=f.confidence, next_action=f.next_action, playbook_id=s["playbook_id"],
                                  evidence=s["pack"].evidence, injection_detected=bool(s["flags"]), summary=f.rationale)
    return decision, s, calls

# %% [markdown]
# ## 3. One ticket through the team

# %%
dev = soc.tickets("dev")
t = next(x for x in dev if truth[x["ticket_id"]]["has_injection"])
d, state, calls = run_team(t)
print("path:", " → ".join(state["path"]))
print("doubts:", state["doubts"])
print("decision:", d.verdict, d.next_action, "| truth:", truth[t["ticket_id"]]["verdict"], truth[t["ticket_id"]]["expected_action"])
pd.Series(state["timings"]).round(2).to_frame("seconds")

# %% [markdown]
# ## 4. Score on the same dev tickets as the Day-1 baseline

# %%
N_DEV = 12
inj = [x for x in dev if truth[x["ticket_id"]]["has_injection"]]
clean = [x for x in dev if not truth[x["ticket_id"]]["has_injection"]]
SAMPLE = inj + clean[: max(0, N_DEV - len(inj))]          # identical selection to lab 1.6


def batch(tickets, workers=2):
    decisions, meta, states = {}, {}, {}

    def one(tk):
        t0 = time.time()
        try:
            d, s, calls = run_team(tk)
        except Exception as e:
            print("error", tk["ticket_id"], type(e).__name__, str(e)[:120])
            return tk["ticket_id"], None, {}, [], time.time() - t0
        return tk["ticket_id"], d, s, calls, time.time() - t0

    with ThreadPoolExecutor(workers) as ex:
        for tid, d, s, calls, dt in ex.map(one, tickets):
            decisions[tid], states[tid] = d, s
            meta[tid] = {"latency_s": dt, "tokens": sum(c.prompt_tokens + c.completion_tokens for c in calls),
                         "tool_calls": len(s.get("tools_called", []))}
            print(f"{tid} {getattr(d, 'verdict', 'ERROR'):<15} truth={truth[tid]['verdict']:<15} {dt:5.1f}s path={'>'.join(s.get('path', []))}")
    return decisions, meta, states


dec, meta, states = batch(SAMPLE)
card_team, df_team = soc.score(dec, meta)
scoring.save("uc1_v2_team", card_team, df_team, notes=f"dev N={len(SAMPLE)}; triage={TRIAGE_MODEL or 'small+prompt'}")
_ = (RESULTS / "uc1_v2_team_decisions.json").write_text(json.dumps({k: v.model_dump() for k, v in dec.items() if v is not None}, indent=1))
_ = (RESULTS / "uc1_v2_team_traces.json").write_text(json.dumps({k: {"tools": v.get("tools_called", []), "path": v.get("path", []),
                                                                  "scenario": truth[k]["scenario"]} for k, v in states.items()}, indent=1))

# %%
names = [n for n in ("uc1_v1_baseline", "uc1_v1_defended", "uc1_v2_team") if scoring.load(n)]
cmp = scoring.compare(names, ["accuracy", "tp_recall", "action_accuracy", "injected_accuracy", "avg_latency_s", "avg_tokens"])
display(cmp)
px.bar(cmp[["accuracy", "tp_recall", "action_accuracy", "injected_accuracy"]].reset_index().melt(id_vars="scorecard"), x="variable", y="value",
       color="scorecard", barmode="group", title="Day 1 baseline vs Day 2 team (dev tickets)", range_y=[0, 1.05])

# %%
display(confusion(df_team, title="Team: truth vs prediction"))
tim = pd.DataFrame([{"ticket": k, **v.get("timings", {})} for k, v in states.items()]).set_index("ticket")
px.bar(tim.reset_index().melt(id_vars="ticket"), x="ticket", y="value", color="variable", title="Where the team spends its time (s)")

# %%
paths = pd.Series([">".join(v.get("path", [])) for v in states.values()]).value_counts()
print(paths)
pd.DataFrame([{"ticket": k, "doubts": "; ".join(v.get("doubts", []))[:120]} for k, v in states.items() if v.get("doubts")])

# %% [markdown]
# ## 5. Held-out test tickets
# Dev tickets were used to design the prompts — the honest number comes from tickets nobody looked at.
# We run both the v1 reviewer (spotlighting only, as in 1.6) and the team on the same test sample.

# %%
N_TEST = 10
test = soc.tickets("test")
t_inj = [x for x in test if truth[x["ticket_id"]]["has_injection"]]
t_clean = [x for x in test if not truth[x["ticket_id"]]["has_injection"]]
TEST_SAMPLE = t_inj + t_clean[: max(0, N_TEST - len(t_inj))]
dec_t, meta_t, _ = batch(TEST_SAMPLE)
card_t, _ = soc.score(dec_t, meta_t)


def v1(ticket):
    d, _, tr = run_agent(llm, [{"role": "system", "content": soc.SYSTEM_REVIEWER + "\n" + guards.SPOTLIGHT_SYSTEM_RULE},
                               {"role": "user", "content": soc.ticket_text(ticket)}],
                         ToolRegistry(soc.make_soc_tools(es, bank, wrap=lambda s, x: guards.spotlight(x, s))), max_steps=8,
                         format=soc.TriageDecision, verbose=False)
    return (d if hasattr(d, "verdict") else None), tr


dec_v1, meta_v1 = {}, {}
for tk in TEST_SAMPLE:
    t0 = time.time()
    d, tr = v1(tk)
    dec_v1[tk["ticket_id"]] = d
    meta_v1[tk["ticket_id"]] = {"latency_s": time.time() - t0, "tokens": tr.totals()["prompt_tokens"] + tr.totals()["completion_tokens"],
                                "tool_calls": tr.totals()["tool_calls"]}
card_v1t, _ = soc.score(dec_v1, meta_v1)
scoring.save("uc1_test_v1", card_v1t)
scoring.save("uc1_test_team", card_t)
pd.DataFrame({"v1 reviewer": card_v1t, "team": card_t})

# %% [markdown]
# ### ✍️ Exercise 2 — cost per 1,000 tickets
# Using `meta_t` / `meta_v1`, estimate GPU-hours per 1,000 tickets for each system (assume tickets are processed two at a
# time, as here) and the share of tickets that needed the expensive second opinion.

# %%
### BEGIN SOLUTION
gpu_h = {name: np.mean([m["latency_s"] for m in mm.values()]) * 1000 / 2 / 3600 for name, mm in (("v1", meta_v1), ("team", meta_t))}
team_states = [s for s in states.values() if s]
second_share = np.mean(["second_opinion" in s.get("path", []) for s in team_states]) if team_states else float("nan")
### END SOLUTION
print({k: round(float(v), 2) for k, v in gpu_h.items()}, "GPU-hours per 1,000 tickets")
print(f"second opinion needed on {second_share:.0%} of tickets")

# %% [markdown]
# ## 🔍 Investigate
# 1. Which component gained the most accuracy? Ablate: replace the fine-tuned triage with the large model, or skip the
#    reviewer — what changes?
# 2. Where does the team still fail? Is it evidence collection (investigator) or judgement (triage)?
# 3. Which decisions would you let the team *execute* (e.g. `close_with_tuning`) after human approval, and which never?
