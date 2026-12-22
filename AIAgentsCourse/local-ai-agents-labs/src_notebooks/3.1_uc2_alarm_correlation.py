# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 3.1 — Use case 2, part 1: from alarm storm to prioritised incidents
#
# **20 November, 870 alarms** from Zabbix, Dynatrace, SolarWinds, vCenter, F5, synthetics and backup — plus 36
# service-desk tickets. Somewhere in there are **five real incidents**. The NOC needs one screen that says:
# *what is broken, what is the root cause, what is the business impact, what is the priority.*
#
# ```
# alarms ─► de-duplicate ─► suppress maintenance ─► topology-aware correlation ─► root cause ─► ITIL priority
#                                                                       └─► link service-desk tickets ─► LLM summary ─► dashboard
# ```
# Most of this is **deterministic** (fast, explainable, testable). The LLM is used where language helps: linking free-text
# tickets and writing the incident summary. Agents come in lab 3.2.

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json
import numpy as np, pandas as pd
import networkx as nx
import plotly.express as px, plotly.graph_objects as go
from pydantic import BaseModel, Field
from labkit import CFG, LLM, Bank, DATA, RESULTS
from labkit import scoring
from labkit.viz import graph_figure

llm = LLM(app="uc2-correlation")
bank = Bank(agent="uc2-correlation")
alarms = pd.DataFrame(bank.alarms(limit=5000))
alarms["time"] = pd.to_datetime(alarms["@timestamp"])
GT = json.loads((DATA / "infra" / "ground_truth_incidents.json").read_text())
print(len(alarms), "alarms from", alarms.source.nunique(), "sources on", alarms.ci_id.nunique(), "CIs")
alarms.head()

# %% [markdown]
# ## 1. The storm

# %%
sev_order = ["critical", "major", "minor", "warning", "info"]
per5 = alarms.set_index("time").groupby("severity").resample("5min").size().reset_index(name="alarms")
px.area(per5, x="time", y="alarms", color="severity", category_orders={"severity": sev_order},
        title="Alarms per 5 minutes — which spikes are real incidents?")

# %%
top = alarms.ci_id.value_counts().head(30).index
heat = alarms[alarms.ci_id.isin(top)].assign(slot=lambda d: d.time.dt.floor("30min")).groupby(["ci_id", "slot"]).size().unstack(fill_value=0)
px.imshow(heat, aspect="auto", color_continuous_scale="Reds", title="Top 30 CIs × time (30-minute slots)")

# %% [markdown]
# ## 2. De-duplicate
# The same check on the same CI firing again and again is *one* problem. Group alarms with the same `(ci_id, check)`
# when the gap between consecutive alarms is ≤ 15 minutes. `OK`/`info` alarms close a group but do not open one.
#
# ### ✍️ Exercise 1 — implement the grouping

# %%
GAP = pd.Timedelta(minutes=15)


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with a 'group' column (int) - same group = same ongoing problem."""
    df = df.sort_values(["ci_id", "check", "time"]).copy()
    ### BEGIN SOLUTION
    new_group = (df.ci_id != df.ci_id.shift()) | (df.check != df.check.shift()) | (df.time - df.time.shift() > GAP)
    df["group"] = new_group.cumsum()
    ### END SOLUTION
    return df


alarms = dedupe(alarms)
groups = (alarms[alarms.state == "PROBLEM"].groupby("group")
          .agg(ci_id=("ci_id", "first"), check=("check", "first"), first=("time", "min"), last=("time", "max"), n=("alarm_id", "size"),
               severity=("severity", lambda s: min(s, key=sev_order.index)), message=("message", "first"), alarm_ids=("alarm_id", list))
          .reset_index())
print(f"{len(alarms)} alarms -> {len(groups)} alarm groups")
groups.sort_values("n", ascending=False).head(10)

# %% [markdown]
# ## 3. Suppress planned maintenance

# %%
mws = bank.maintenance_windows()
print(mws)


def in_maintenance(row):
    return any(row.ci_id == m["ci_id"] and pd.Timestamp(m["start"]) <= row["first"] <= pd.Timestamp(m["end"]) for m in mws)


groups["maintenance"] = groups.apply(in_maintenance, axis=1)
active = groups[~groups.maintenance].copy()
print(f"suppressed {groups.maintenance.sum()} groups in maintenance -> {len(active)} active groups")

# %% [markdown]
# ## 4. Topology
# The CMDB knows what depends on what. Edge types carry meaning:
# `depends_on` (app → db), `runs_on` (VM → host), `connected_to` (host → switch), `sends_logs_to` (host → log server).

# %%
cis = {c["ci_id"]: c for c in bank.cis()}
rels = bank.relations()
G = nx.DiGraph()
for c in cis.values():
    G.add_node(c["ci_id"], type=c["type"])
for r in rels:
    G.add_edge(r["source"], r["target"], type=r["type"])
window = active[(active["first"] >= "2026-11-20T09:10Z") & (active["first"] <= "2026-11-20T10:10Z")]
hl = {c: "#d62728" for c in window.ci_id}
H = G.edge_subgraph([(a, b) for a, b, d in G.edges(data=True) if d["type"] != "sends_logs_to"]).copy()
graph_figure(H, highlight=hl, title="CMDB topology — red: CIs alarming between 09:10 and 10:10")

# %% [markdown]
# ## 5. Correlate and find the root cause
# Idea: an alarm on X is a **symptom** if something X (transitively) depends on is alarming at the same time.
# The **root** is the deepest alarming dependency — the one whose own dependencies are quiet.
# Semantics matter: a "log forwarding" alarm points along `sends_logs_to`; everything else along `depends_on/runs_on/connected_to`.
#
# ### ✍️ Exercise 2 — `find_root(group)`
# Return the CI that is the most downstream *alarming* dependency of the group's CI during its time window
# (±15 min), or the group's own CI if none of its dependencies alarm. Use `reachable(ci, edge_types)` and `alarming(ci, start, end)`.

# %%
EDGE_TYPES = {"log_forwarding": {"sends_logs_to"}}
DEFAULT_EDGES = {"depends_on", "runs_on", "connected_to"}
SLACK = pd.Timedelta(minutes=15)


def reachable(ci, edge_types):
    seen, stack = set(), [ci]
    while stack:
        cur = stack.pop()
        for _, nxt, d in G.out_edges(cur, data=True):
            if d["type"] in edge_types and nxt not in seen:
                seen.add(nxt); stack.append(nxt)
    return seen


SIGNIFICANT = {"critical", "major", "minor"}      # warnings/info can be symptoms, but never explain other alarms
HOLD = pd.Timedelta(minutes=45)                   # a problem without an OK is assumed to persist for a while after its last alarm


def alarming(ci, start, end):
    g = active[(active.ci_id == ci) & (active.severity.isin(SIGNIFICANT))]
    return bool(((g["first"] <= end + SLACK) & (g["last"] + HOLD >= start - SLACK)).any())


TYPE_RANK = {"storage_array": 0, "network_switch": 0, "message_queue": 0, "log_server": 0, "load_balancer": 1, "database": 1,
             "hypervisor_host": 1, "application_server": 2, "business_service": 3}


def find_root(row) -> str:
    edges = EDGE_TYPES.get(row.check, DEFAULT_EDGES)
    ### BEGIN SOLUTION
    cands = [c for c in reachable(row.ci_id, edges) if alarming(c, row["first"], row["last"])]
    if not cands:
        return row.ci_id
    # deepest = candidates that have no alarming dependency themselves
    deepest = [c for c in cands if not any(alarming(x, row["first"], row["last"]) for x in reachable(c, edges))]
    deepest = deepest or cands
    first_time = lambda c: active[active.ci_id == c]["first"].min()
    return sorted(deepest, key=lambda c: (TYPE_RANK.get(cis[c]["type"], 2), first_time(c)))[0]
    ### END SOLUTION


active["root"] = active.apply(find_root, axis=1)
# incidents = groups with the same root that are close in time
active = active.sort_values(["root", "first"])
active["incident"] = ((active.root != active.root.shift()) | (active["first"] - active["last"].shift() > pd.Timedelta(minutes=60))).cumsum()
active["incident"] = "P-" + active["incident"].astype(str).str.zfill(3)
inc = (active.groupby("incident").agg(root=("root", "first"), start=("first", "min"), end=("last", "max"), groups=("group", "size"),
                                     alarms=("n", "sum"), cis=("ci_id", lambda s: sorted(set(s))), worst=("severity", lambda s: min(s, key=sev_order.index)))
       .reset_index().sort_values("alarms", ascending=False))
print(f"{len(active)} active groups -> {len(inc)} candidate incidents ({(inc.groups > 1).sum()} multi-CI)")
inc.head(10)

# %% [markdown]
# ### Evaluate against ground truth
# * **Adjusted Rand Index** of alarm → incident assignment (1 = perfect, 0 = random)
# * **root-cause accuracy**: for each real incident, does the predicted incident holding most of its alarms have the right root?
# * **noise isolation**: share of noise alarms that ended up in single-group "incidents" (not merged into real ones)

# %%
from sklearn.metrics import adjusted_rand_score
a2i = {aid: row.incident for row in active.itertuples() for aid in row.alarm_ids}
truth_map = GT["alarm_to_incident"]
ids = [a for a in a2i if truth_map.get(a) not in (None, "MAINT")]
ari = adjusted_rand_score([truth_map[a] for a in ids], [a2i[a] for a in ids])
rows = []
for t in GT["incidents"]:
    pred = pd.Series([a2i.get(a) for a in t["alarm_ids"] if a in a2i]).value_counts()
    best = pred.index[0] if len(pred) else None
    root = inc.set_index("incident").root.get(best) if best else None
    rows.append({"truth": t["incident_id"], "true_root": t["root_ci"], "pred_incident": best, "pred_root": root,
                 "root_ok": root == t["root_ci"], "coverage": round(pred.iloc[0] / len(t["alarm_ids"]), 2) if len(pred) else 0})
rc = pd.DataFrame(rows)
noise = [a for a, i in truth_map.items() if i is None and a in a2i]
single = set(inc[inc.groups == 1].incident)
noise_iso = np.mean([a2i[a] in single for a in noise])
print(f"ARI={ari:.3f}   root-cause accuracy={rc.root_ok.mean():.2f}   noise isolated={noise_iso:.2f}")
rc

# %% [markdown]
# ## 6. ITIL priority = impact × urgency
# **Impact** from the CMDB: which business services depend on the root CI (customer-facing → high).
# **Urgency**: critical/major alarms happening now → high; warnings about the future (e.g. certificate in 5 days) → low.

# %%
MATRIX = {("high", "high"): "P1", ("high", "medium"): "P2", ("high", "low"): "P3", ("medium", "high"): "P2", ("medium", "medium"): "P3",
          ("medium", "low"): "P4", ("low", "high"): "P3", ("low", "medium"): "P4", ("low", "low"): "P4"}
CUSTOMER = {c for c, v in cis.items() if v.get("customer_facing")}


def priority(row):
    services = set(bank.impact(row.root)["impacted_services"]) | ({row.root} if row.root in CUSTOMER else set())
    service_alarm = any(cis.get(c, {}).get("type") == "business_service" for c in row.cis)       # customers feel it now
    future_risk = bool(set(active[active.incident == row.incident].check) & {"cert_expiry"})      # will hit customers soon
    if services & CUSTOMER and (service_alarm or future_risk):
        impact = "high"
    elif services or len(row.cis) >= 5:
        impact = "medium"
    else:
        impact = "low"
    urgency = ("high" if row.worst == "critical" or (row.worst == "major" and services)
               else "medium" if row.worst in ("major", "minor") else "low")
    return pd.Series({"impact": impact, "urgency": urgency, "priority": MATRIX[(impact, urgency)], "services": sorted(services)})


inc = pd.concat([inc.reset_index(drop=True), inc.reset_index(drop=True).apply(priority, axis=1)], axis=1)
true_pr = {t["incident_id"]: t["priority"] for t in GT["incidents"]}
rc["pred_priority"] = rc.pred_incident.map(inc.set_index("incident").priority)
rc["true_priority"] = rc.truth.map(true_pr)
print("priority accuracy:", (rc.pred_priority == rc.true_priority).mean())
rc[["truth", "true_root", "pred_root", "true_priority", "pred_priority"]]

# %% [markdown]
# ## 7. Link service-desk tickets
# Tickets are free text ("clients' cards refused in shops"). We embed each ticket and a description of each candidate
# incident (root, CIs, services) and pick the most similar incident **among those active when the ticket was opened**.

# %%
tickets = pd.DataFrame(bank.tickets("SERVICE_DESK"))
tickets["time"] = pd.to_datetime(tickets.created)
major = inc[(inc.groups > 1) | (inc.priority.isin(["P1", "P2", "P3"]))].copy()
svc_names = {c: v["name"] for c, v in cis.items() if v["type"] == "business_service"}
major["text"] = major.apply(lambda r: f"Problem on {r.root} ({cis[r.root]['type']}). Affected: {', '.join(svc_names.get(s, s) for s in r.services)}. "
                                      f"Components: {', '.join(r.cis[:12])}. {active[active.incident == r.incident].message.iloc[0]}", axis=1)
Ve = llm.embed(major.text.tolist(), prefix="search_document: ")
Vt = llm.embed((tickets.summary + ". " + tickets.description).tolist(), prefix="search_query: ")
sim = Vt @ Ve.T / (np.linalg.norm(Vt, axis=1, keepdims=True) * np.linalg.norm(Ve, axis=1))
links = []
for i, t in tickets.iterrows():
    in_window = ((major.start - pd.Timedelta(minutes=10) <= t.time) & (t.time <= major.end + pd.Timedelta(minutes=45))).values
    s = np.where(in_window, sim[i], -1)
    j = int(np.argmax(s))
    links.append(major.iloc[j].incident if s[j] > 0.35 else None)
tickets["incident"] = links
pred_to_truth = dict(zip(rc.pred_incident, rc.truth))
tickets["pred_truth_incident"] = tickets.incident.map(pred_to_truth)
tickets["true_incident"] = tickets.ticket_id.map(GT["ticket_to_incident"])
link_acc = (tickets.pred_truth_incident.fillna("none") == tickets.true_incident.fillna("none")).mean()
print(f"ticket linking accuracy: {link_acc:.2f}")
tickets[["ticket_id", "summary", "incident", "pred_truth_incident", "true_incident"]].head(15)

# %% [markdown]
# ## 8. Incident summaries with the LLM (from facts, not raw alarms)
# We give the model a compact fact sheet — a few hundred tokens instead of hundreds of alarms.

# %%
class IncidentSummary(BaseModel):
    title: str = Field(description="max 12 words")
    business_impact: str
    suspected_cause: str
    first_checks: list[str] = Field(description="2-4 read-only checks an engineer should run first")


summaries = {}
for r in inc[inc.priority.isin(["P1", "P2", "P3"])].sort_values("priority").head(6).itertuples():
    msgs = active[active.incident == r.incident].sort_values("first").message.drop_duplicates().head(8).tolist()
    linked = tickets[tickets.incident == r.incident].summary.tolist()[:5]
    facts = {"root_ci": r.root, "root_type": cis[r.root]["type"], "priority": r.priority, "impact": r.impact, "urgency": r.urgency,
             "start": str(r.start), "alarm_groups": r.groups, "alarms": int(r.alarms), "affected_cis": r.cis[:15],
             "business_services": [svc_names.get(s, s) for s in r.services], "sample_alarm_messages": msgs, "user_tickets": linked}
    summaries[r.incident] = {**facts, **llm.json("Write the incident summary for the NOC from these facts:\n" + json.dumps(facts, default=str),
                                                 IncidentSummary, options={"temperature": 0}).model_dump()}
pd.DataFrame(summaries).T[["priority", "root_ci", "title", "business_impact", "suspected_cause"]]

# %% [markdown]
# ## 9. The NOC dashboard

# %%
board = inc[inc.priority.isin(["P1", "P2", "P3"])].copy()
board["label"] = board.apply(lambda r: f"{r.priority} {r.root} ({r.alarms} alarms)", axis=1)
board["tickets"] = board.incident.map(tickets.groupby("incident").size()).fillna(0).astype(int)
fig = px.timeline(board, x_start="start", x_end="end", y="label", color="priority",
                  color_discrete_map={"P1": "#d62728", "P2": "#ff7f0e", "P3": "#e7ba52"}, hover_data=["services", "tickets", "groups"],
                  title=f"NOC view 2026-11-20: {len(alarms)} alarms → {len(board)} prioritised incidents")
fig.update_yaxes(autorange="reversed", title="")
fig.show()
go.Figure(go.Table(header=dict(values=["Priority", "Root CI", "Title", "Impact", "Tickets"]),
                   cells=dict(values=[[summaries.get(i, {}).get("priority", p) for i, p in zip(board.incident, board.priority)],
                                      board.root, [summaries.get(i, {}).get("title", "") for i in board.incident],
                                      [summaries.get(i, {}).get("business_impact", "") for i in board.incident], board.tickets])))

# %%
funnel = pd.DataFrame({"stage": ["raw alarms", "alarm groups", "after maintenance", "incidents", "P1-P3 incidents"],
                       "count": [len(alarms), len(groups), len(active), len(inc), len(board)]})
px.funnel(funnel, x="count", y="stage", title="Noise reduction")

# %%
_ = (RESULTS / "uc2_incidents.json").write_text(json.dumps(
    [{"incident": r.incident, "root": r.root, "priority": r.priority, "services": r.services, "cis": r.cis, "start": str(r.start),
      "end": str(r.end), "summary": summaries.get(r.incident)} for r in board.itertuples()], indent=1, default=str))
card = {"alarms": len(alarms), "incidents_p1_p3": len(board), "reduction_ratio": round(len(alarms) / max(1, len(board)), 1), "ARI": round(ari, 3),
        "root_cause_accuracy": round(rc.root_ok.mean(), 3), "priority_accuracy": round((rc.pred_priority == rc.true_priority).mean(), 3),
        "ticket_link_accuracy": round(link_acc, 3), "noise_isolated": round(noise_iso, 3)}
scoring.save("uc2_correlation", card, rc)
pd.Series(card).to_frame("value")

# %% [markdown]
# ## 🔍 Investigate
# 1. Which real incident is hardest? Look at the `lb-ext-01` pool-member alarms during INC-B — what information would
#    link them to the switch problem (hint: the alarm *message* names the pool member)?
# 2. What happens to correlation if the CMDB is wrong (a missing `runs_on` edge)? Remove one edge and re-run.
# 3. Which parts would you let an LLM do, and which must stay deterministic for audit?
