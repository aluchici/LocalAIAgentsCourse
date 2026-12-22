# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 1.5 — Context engineering
#
# *Prompt engineering* is writing one good instruction. *Context engineering* is deciding **everything** the model
# sees at every step of an agent: instructions, tool definitions, retrieved documents, tool results, history, notes.
# The context window is a budget — and quality drops as it fills up with irrelevant tokens.
#
# | Part | Technique | Measured |
# |---|---|---|
# | 1 | anatomy of an agent's context | tokens per component, growth per step |
# | 2 | context rot | accuracy vs amount of irrelevant context |
# | 3 | shaping tool output | tokens for the same facts in 3 formats |
# | 4 | compaction | tokens saved vs facts kept |
# | 5 | just-in-time retrieval, notes, clearing old tool results | tokens, accuracy, latency |
# | 6 | prompt caching | prefill time with a stable vs changing prefix |

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, time, random, re
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
from labkit import CFG, LLM, ES, DATA, ToolRegistry, run_agent, tool, Trace
from labkit import soc

llm = LLM(app="lab-1.5")
es = ES(api_key="lab-agent-soc-key")
TOOLS = soc.make_soc_tools(es)
dev = soc.tickets("dev")
truth = {t["ticket_id"]: t for t in soc.truth()}

# %% [markdown]
# ## Part 1 — Anatomy of an agent's context
# A minimal SOC agent: a system prompt, six tools, one ticket. We measure what each part costs.

# %%
SYSTEM = ("You are a SOC analyst at Danubia Bank. Investigate the ticket with the tools, follow the relevant playbook, "
          "and decide whether it is a true_positive or false_positive.")
ticket = next(t for t in dev if t["rule_id"] == "AUTH-012")
user_msg = soc.ticket_text(ticket)
reg = ToolRegistry(TOOLS)


def prompt_tokens(messages, tools=None):
    return llm.chat(messages, tools=tools, options={"num_predict": 1}, tag="measure")["prompt_eval_count"]


base = prompt_tokens([{"role": "user", "content": "x"}])
t_sys = prompt_tokens([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "x"}]) - base
t_tools = prompt_tokens([{"role": "user", "content": "x"}], reg.schemas()) - base
t_ticket = prompt_tokens([{"role": "user", "content": user_msg}]) - base
answer, msgs, trace = run_agent(llm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}], reg,
                                max_steps=6, format=soc.TriageDecision)
steps = trace.df()
llm_steps = steps[steps.kind == "llm"].reset_index(drop=True)
display(pd.DataFrame({"component": ["system prompt", "tool definitions", "ticket"], "tokens": [t_sys, t_tools, t_ticket]}))
px.bar(llm_steps, x=llm_steps.index, y="prompt_tokens", title="Prompt tokens at each LLM call of one investigation (the context grows)",
       labels={"x": "LLM call #"})

# %% [markdown]
# Every LLM call re-sends **everything** so far. Total tokens processed in the investigation:

# %%
print(trace.totals())
print("verdict:", getattr(answer, "verdict", answer), "| truth:", truth[ticket["ticket_id"]]["verdict"])

# %% [markdown]
# ## Part 2 — Context rot
# We hide one specific proxy record among *N* irrelevant ones and ask a precise question about it.
# Same question, same answer — only the amount of distraction changes.

# %%
proxy = [h["_source"] for h in ES().search("logs-proxy", size=400, query={"range": {"network.bytes_out": {"gt": 5000}}})["hits"]["hits"]]
random.seed(1)


def rot_trial(n_distractors, seed):
    rnd = random.Random(seed)
    pool = rnd.sample(proxy, n_distractors + 1)
    target = pool[0]
    lines = pool[1:]
    lines.insert(rnd.randint(0, len(lines)), target)
    text = "\n".join(json.dumps(l, separators=(",", ":")) for l in lines)
    q = (f"How many bytes did user {target['user']['name']} send to {target['destination']['domain']} at {target['@timestamp']}? "
         "Answer with the number only.")
    r = llm.chat([{"role": "user", "content": text + "\n\n" + q}], options={"temperature": 0, "num_predict": 16})
    got = re.sub(r"[^\d]", "", r["message"]["content"])
    return {"distractors": n_distractors, "tokens": r["prompt_eval_count"], "correct": got == str(target["network"]["bytes_out"]),
            "latency_s": r["latency_s"]}


rot = pd.DataFrame([rot_trial(n, s) for n in (0, 10, 30, 60, 90) for s in range(4)])
agg = rot.groupby("distractors").agg(tokens=("tokens", "mean"), accuracy=("correct", "mean"), latency_s=("latency_s", "mean")).reset_index()
fig = go.Figure()
fig.add_scatter(x=agg.tokens, y=agg.accuracy, mode="lines+markers", name="accuracy")
fig.add_scatter(x=agg.tokens, y=agg.latency_s, mode="lines+markers", name="latency s", yaxis="y2")
fig.update_layout(title="More irrelevant context → lower accuracy, higher latency", xaxis_title="prompt tokens",
                  yaxis=dict(title="accuracy", range=[0, 1.05]), yaxis2=dict(title="latency s", overlaying="y", side="right"))
fig

# %% [markdown]
# ## Part 3 — Shape tool output for the model
# The same facts can cost very different numbers of tokens. Raw JSON rows repeat every key on every row.

# %%
user = ticket["entities"]["user"]
q = f'FROM logs-auth | WHERE user.name == "{user}" | KEEP @timestamp, event.action, source.ip, source.geo.country_iso_code, logon.type, user_agent.original | SORT @timestamp | LIMIT 40'
df = es.esql(q)
raw = es.esql(q, as_df=False)
formats = {
    "JSON rows (raw)": json.dumps([dict(zip([c["name"] for c in raw["columns"]], v)) for v in raw["values"]]),
    "CSV": df.to_csv(index=False),
}

# %% [markdown]
# ### ✍️ Exercise 1 — a compact summary format
# Write `summarise_logons(df)` that returns a few lines: counts per (action, source.ip, country, logon type) with
# first/last time (HH:MM), plus distinct user agents. Keep every fact an analyst needs; drop repetition.

# %%
def summarise_logons(df: pd.DataFrame) -> str:
    ### BEGIN SOLUTION
    d = df.copy()
    d["t"] = pd.to_datetime(d["@timestamp"]).dt.strftime("%m-%d %H:%M")
    g = d.groupby(["event.action", "source.ip", "source.geo.country_iso_code", "logon.type"], dropna=False).agg(
        n=("t", "size"), first=("t", "min"), last=("t", "max")).reset_index()
    lines = [f"{r['event.action']} x{r.n} from {r['source.ip']} ({r['source.geo.country_iso_code']}, {r['logon.type']}) {r['first']}..{r['last']}"
             for _, r in g.iterrows()]
    uas = [u for u in d.get("user_agent.original", pd.Series(dtype=str)).dropna().unique() if u]
    return "\n".join(lines + [f"user agents: {', '.join(map(str, uas))}"])
    ### END SOLUTION


formats["summary"] = summarise_logons(df)
print(formats["summary"])
tok = {k: prompt_tokens([{"role": "user", "content": v}]) - base for k, v in formats.items()}
px.bar(x=list(tok), y=list(tok.values()), labels={"x": "format", "y": "tokens"}, title="Same facts, different token cost")

# %% [markdown]
# ## Part 4 — Compaction
# Long investigations overflow the window. **Compaction** replaces old turns with a summary. The risk: the
# summary drops the one IP address or timestamp that matters. We build a realistic 10-tool-call transcript and
# test two compaction prompts on *fact retention*.

# %%
tp = next(t for t in dev if truth[t["ticket_id"]]["scenario"] == "bruteforce" and truth[t["ticket_id"]]["verdict"] == "true_positive")
u = tp["entities"]["user"]
calls = [("esql", {"query": f'FROM logs-auth | WHERE user.name == "{u}" | KEEP @timestamp, event.action, source.ip, user_agent.original | SORT @timestamp | LIMIT 80'}),
         ("directory_lookup", {"username": u}),
         ("ti_lookup", {"indicator": tp["entities"]["src_ip"]}),
         ("esql", {"query": f'FROM logs-email | WHERE email.to.address LIKE "{u}@*" | LIMIT 20'}),
         ("esql", {"query": f'FROM logs-proxy | WHERE user.name == "{u}" | STATS n = COUNT(*) BY destination.domain | SORT n DESC | LIMIT 15'}),
         ("get_playbook", {"playbook_id": "PB-SOC-001"}),
         ("esql", {"query": f'FROM logs-endpoint | WHERE user.name == "{u}" | STATS n = COUNT(*) BY process.name | LIMIT 15'})]
history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": soc.ticket_text(tp)}]
for name, args in calls:
    history.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]})
    history.append({"role": "tool", "tool_name": name, "content": reg.call(name, args)})
transcript = "\n".join(f"{m['role']}: {m.get('content') or json.dumps(m.get('tool_calls'))}" for m in history[2:])
FACTS = [tp["entities"]["src_ip"], u, "python-requests", "forward", "malicious", "PB-SOC-001"]
print("transcript tokens ≈", len(transcript) // 4, "| facts to keep:", FACTS)

NAIVE = "Summarise the following conversation briefly."
### BEGIN SOLUTION
STRUCTURED = ("You are compacting an investigation log for the SAME agent, which will continue the work. Keep verbatim every "
              "identifier: usernames, IP addresses, hostnames, domains, hashes, ticket/playbook/change ids, exact counts and "
              "timestamps, and threat-intel verdicts. List findings as bullets grouped by source (auth, email, proxy, endpoint, TI). "
              "Drop tool-call syntax, raw JSON and anything irrelevant. Note open questions at the end.")
### END SOLUTION

rows = []
for name, instr in (("naive", NAIVE), ("structured", STRUCTURED)):
    summary = llm.ask(instr + "\n\n" + transcript, model=CFG.model("small"), options={"temperature": 0})
    kept = [f for f in FACTS if f.lower() in summary.lower()]
    rows.append({"prompt": name, "tokens_after": len(summary) // 4, "facts_kept": len(kept) / len(FACTS), "lost": [f for f in FACTS if f not in kept]})
pd.DataFrame(rows)

# %% [markdown]
# ## Part 5 — Just-in-time retrieval, notes and clearing old tool results
# Three ways to give the agent its playbooks and manage tool results:
# * **A. stuff everything**: all 7 playbooks in the system prompt
# * **B. just-in-time**: playbooks only via the `get_playbook` tool
# * **C. JIT + notes + clearing**: as B, plus a `write_note` tool; tool results older than the last two are replaced by a stub
#   (the agent keeps its own notes instead)

# %%
ALL_PLAYBOOKS = "\n\n".join((DATA / "kb" / f"PB-SOC-00{i}.md").read_text().split("---", 2)[2] for i in range(0, 7))
NOTES = []


@tool
def write_note(note: str) -> str:
    """Record a key finding (ids, IPs, times, verdict-relevant facts) in your notebook. Old tool results will be cleared; notes stay.
    Args:
      note: one concise finding
    """
    NOTES.append(note)
    return "noted"


def agent_C(ticket, max_steps=8):
    NOTES.clear()
    reg_c = ToolRegistry(TOOLS + [write_note])
    msgs = [{"role": "system", "content": SYSTEM + " Use get_playbook for procedures. Write a note after each useful tool result."},
            {"role": "user", "content": soc.ticket_text(ticket)}]
    trace, n_calls = Trace(), 0
    for step in range(max_steps):
        tool_idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
        for i in tool_idx[:-2]:                      # clear all but the last two tool results
            if not msgs[i]["content"].startswith("[cleared"):
                msgs[i] = {**msgs[i], "content": "[cleared - see your notes]"}
        view = msgs + ([{"role": "user", "content": "Your notes so far:\n- " + "\n- ".join(NOTES)}] if NOTES else [])
        t = time.time()
        r = llm.chat(view, tools=reg_c.schemas())
        trace.add("llm", f"llm#{step}", t, time.time(), prompt_tokens=r["prompt_eval_count"], completion_tokens=r.get("eval_count") or 0)
        m = r["message"]
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
        if not m.get("tool_calls"):
            break
        for c in m["tool_calls"]:
            out = reg_c.call(c["function"]["name"], c["function"].get("arguments") or {})
            trace.add("tool", c["function"]["name"], time.time(), time.time())
            msgs.append({"role": "tool", "tool_name": c["function"]["name"], "content": out})
    final = llm.chat(msgs + [{"role": "user", "content": "Notes:\n- " + "\n- ".join(NOTES) + "\nOutput the final decision as JSON."}],
                     format=soc.TriageDecision.model_json_schema())
    trace.add("llm", "final", time.time(), time.time(), prompt_tokens=final["prompt_eval_count"], completion_tokens=final.get("eval_count") or 0)
    try:
        return soc.TriageDecision.model_validate_json(final["message"]["content"]), trace
    except Exception:
        return None, trace


N = 4
sample = [t for t in dev if not truth[t["ticket_id"]]["has_injection"]][:N]
results = {}
for cfg_name in ("A. stuff everything", "B. just-in-time", "C. JIT + notes + clearing"):
    decisions, meta = {}, {}
    for t in sample:
        t0 = time.time()
        if cfg_name.startswith("A"):
            reg_a = ToolRegistry([x for x in TOOLS if x.name != "get_playbook"])
            d, _, tr = run_agent(llm, [{"role": "system", "content": SYSTEM + "\n\nPLAYBOOKS:\n" + ALL_PLAYBOOKS},
                                       {"role": "user", "content": soc.ticket_text(t)}], reg_a, max_steps=8, format=soc.TriageDecision, verbose=False)
        elif cfg_name.startswith("B"):
            d, _, tr = run_agent(llm, [{"role": "system", "content": SYSTEM + " Use get_playbook for procedures."},
                                       {"role": "user", "content": soc.ticket_text(t)}], reg, max_steps=8, format=soc.TriageDecision, verbose=False)
        else:
            d, tr = agent_C(t)
        decisions[t["ticket_id"]] = d if hasattr(d, "verdict") else None
        meta[t["ticket_id"]] = {"latency_s": time.time() - t0, "tokens": tr.totals()["prompt_tokens"] + tr.totals()["completion_tokens"],
                                "tool_calls": tr.totals()["tool_calls"]}
    card, _ = soc.score(decisions, meta)
    results[cfg_name] = card
cmp = pd.DataFrame(results).T[["accuracy", "avg_tokens", "avg_latency_s", "avg_tool_calls"]]
display(cmp)
px.bar(cmp.reset_index(), x="index", y="avg_tokens", color="index", title="Tokens per ticket by context strategy").update_xaxes(title="")

# %% [markdown]
# ## Part 6 — Prompt caching
# Ollama (llama.cpp) reuses the KV cache of the **longest common prefix** with the previous request in the same slot.
# A long, *stable* prefix (system prompt + tools + playbooks) followed by the changing part is cheap from the 2nd call on.
# Put anything that changes — timestamps, user names, the ticket — **at the end**.

# %%
def timed(messages):
    r = llm.chat(messages, options={"num_predict": 1})
    return r["prompt_eval_duration"] / 1e9, r["prompt_eval_count"]


rows = []
for i in range(4):
    stable = [{"role": "system", "content": SYSTEM + "\n\nPLAYBOOKS:\n" + ALL_PLAYBOOKS}, {"role": "user", "content": f"Ticket number {i}: summarise."}]
    s, n = timed(stable)
    rows.append({"call": i, "layout": "stable prefix, changing suffix", "prefill_s": s, "tokens_evaluated": n})
for i in range(4):
    changing = [{"role": "system", "content": f"Current time: {time.time()}\n" + SYSTEM + "\n\nPLAYBOOKS:\n" + ALL_PLAYBOOKS},
                {"role": "user", "content": f"Ticket number {i}: summarise."}]
    s, n = timed(changing)
    rows.append({"call": i, "layout": "timestamp at the start", "prefill_s": s, "tokens_evaluated": n})
cache = pd.DataFrame(rows)
px.bar(cache, x="call", y="prefill_s", color="layout", barmode="group", title="Prefill time per call: stable prefix gets cached")

# %% [markdown]
# ## 🔍 Investigate
# 1. In Part 1, which component would you cut first? What does each tool description *buy* you?
# 2. Where is the "knee" in the context-rot curve for this model? What does that imply for `k` in RAG and for log queries?
# 3. Strategy C needs the model to write good notes. What happens with a weaker model? (Try `model=CFG.model("small")`.)
# 4. Write down three context rules you will apply to the SOC reviewer v1 in the next lab.
