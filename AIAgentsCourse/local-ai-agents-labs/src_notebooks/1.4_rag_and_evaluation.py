# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Lab 1.4 — RAG design and evaluation
#
# The SOC agent needs the bank's playbooks and policies. **Retrieval-Augmented Generation (RAG)** = find the right
# passages, put them in the context, and make the model answer *from them*, with citations.
#
# ```
# documents → chunking → embeddings ─┐
#                                    ├─► index (Elasticsearch: text + vector + ACL fields)
# question → BM25 ─┐                 │
# question → kNN ──┴─► fusion (RRF) ─► reranker ─► top-k chunks ─► LLM ─► answer + citations
#                         ▲ document-level security filters every step by the user's groups
# ```
# We measure each stage on a 44-question evaluation set — never tune RAG by eyeballing a few answers.

# %%
import sys, pathlib
ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "labkit").exists())
sys.path.insert(0, str(ROOT))

import json, time
import numpy as np, pandas as pd
import plotly.express as px
from pydantic import BaseModel, Field
from labkit import CFG, LLM, ES, DATA
from labkit import rag, scoring

llm = LLM(app="lab-1.4")
es = ES()
docs = rag.load_kb()
qs = rag.load_eval()
pd.DataFrame(docs)[["doc_id", "title", "type", "classification", "allowed_groups"]]

# %% [markdown]
# ## 1. Chunking
# Two strategies: fixed windows of 120 words (20 overlap) vs. heading-aware sections (≤250 words).
# Heading-aware chunks keep lists and tables together and carry their section title as context.

# %%
chunks = {"fixed": [c for d in docs for c in rag.chunk_fixed(d, 120, 20)],
          "heading": [c for d in docs for c in rag.chunk_by_heading(d, 250)]}
stats = pd.concat([pd.DataFrame({"strategy": k, "words": [len(c["text"].split()) for c in v]}) for k, v in chunks.items()])
print({k: len(v) for k, v in chunks.items()})
px.histogram(stats, x="words", color="strategy", barmode="overlay", nbins=30, title="Chunk sizes")

# %% [markdown]
# Look at how the *same* passage is cut. A fixed window can split the "false-positive criteria" list of a playbook
# away from its heading; the heading-aware chunk keeps it whole:

# %%
pb = "PB-SOC-001"
for strat in ("fixed", "heading"):
    print(f"===== {strat}")
    for c in chunks[strat]:
        if c["doc_id"] == pb and "False-positive" in c["text"]:
            print(c["context_text"][:600], "\n---")

# %% [markdown]
# ## 2. Embeddings and indexing
# `nomic-embed-text` produces 768-dimensional vectors and expects task prefixes (`search_document:` / `search_query:`).
# Each chunk is stored with its text, vector **and its access-control fields**.

# %%
def build_index(strategy):
    name = f"lab-kb-{strategy}"
    cs = chunks[strategy]
    t0 = time.time()
    vecs = llm.embed([c["context_text"] for c in cs], prefix="search_document: ")
    es.delete_index(name)
    es.create_index(name, {"properties": {"text": {"type": "text"}, "title": {"type": "text"}, "doc_id": {"type": "keyword"},
                                          "allowed_groups": {"type": "keyword"}, "vec": {"type": "dense_vector", "dims": vecs.shape[1]}}})
    es.bulk_index(name, [{**c, "vec": v.tolist()} for c, v in zip(cs, vecs)], id_field="chunk_id")
    print(f"{name}: {len(cs)} chunks embedded+indexed in {time.time() - t0:.1f}s")
    return vecs


vectors = {s: build_index(s) for s in chunks}

# %% [markdown]
# A 2-D projection of the heading-chunk vectors (PCA). Documents of the same kind cluster together — the vectors
# capture topic, not just words.

# %%
V = vectors["heading"] - vectors["heading"].mean(0)
_, _, vt = np.linalg.svd(V, full_matrices=False)
xy = V @ vt[:2].T
meta = pd.DataFrame(chunks["heading"])
px.scatter(x=xy[:, 0], y=xy[:, 1], color=meta["type"], hover_name=meta["chunk_id"], hover_data={"section": meta["section"]},
           title="Knowledge-base chunks in embedding space (PCA)")

# %% [markdown]
# ## 3. Retrieval: BM25, kNN, hybrid, rerank
# * **BM25** — exact words, great for IDs, IPs, codes (`PB-SOC-004`, `198.51.100.0/25`)
# * **kNN** — meaning, great for paraphrases ("account got hijacked" ≈ "account takeover")
# * **Hybrid** — combine both rankings with **Reciprocal Rank Fusion**: `score(d) = Σ 1/(k + rank_i(d))`, k = 60
#
# ### ✍️ Exercise 1 — implement RRF

# %%
def my_rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Return ids sorted by fused score (best first)."""
    ### BEGIN SOLUTION
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])]
    ### END SOLUTION


assert my_rrf([["a", "b", "c"], ["c", "a", "d"]])[:2] == ["a", "c"]

# %%
def bm25(client, index, q, k=20):
    res = client.search(index, size=k, _source=["chunk_id"], query={"multi_match": {"query": q, "fields": ["text", "title^2"]}})
    return [h["_id"] for h in res["hits"]["hits"]]


def knn(client, index, q, k=20):
    qv = llm.embed(q, prefix="search_query: ")[0].tolist()
    res = client.search(index, size=k, _source=["chunk_id"], knn={"field": "vec", "query_vector": qv, "k": k, "num_candidates": 200})
    return [h["_id"] for h in res["hits"]["hits"]]


reranker = rag.get_reranker(llm)
chunk_text = {c["chunk_id"]: c["context_text"] for s in chunks for c in chunks[s]}


def retrieve(q, method="hybrid", strategy="heading", client=None, k=5):
    client = client or es
    index = f"lab-kb-{strategy}"
    if method == "bm25":
        return bm25(client, index, q, k)
    if method == "knn":
        return knn(client, index, q, k)
    fused = my_rrf([bm25(client, index, q), knn(client, index, q)])
    if method == "hybrid":
        return fused[:k]
    cand = fused[:20]                                   # hybrid+rerank
    scores = reranker.score(q, [chunk_text[c] for c in cand])
    return [c for _, c in sorted(zip(scores, cand), key=lambda x: -x[0])][:k]


print(retrieve("What do I do when a mailbox forwards mail outside after a weird logon?", "hybrid+rerank"))

# %% [markdown]
# ### Evaluate retrieval
# For every answerable question we know the gold documents. Metrics: **hit@3** (a gold doc in the top 3),
# **recall@5**, **MRR** (1/rank of the first gold doc).

# %%
answerable = [q for q in qs if q["answerable"] and q["gold_doc_ids"]]
rows = []
for strategy in chunks:
    for method in ("bm25", "knn", "hybrid", "hybrid+rerank"):
        for q in answerable:
            got = rag.dedupe_docs(retrieve(q["question"], method, strategy, k=10))
            rows.append({"strategy": strategy, "method": method, "qid": q["qid"], "hit@3": rag.hit_at_k(got, q["gold_doc_ids"], 3),
                         "recall@5": rag.recall_at_k(got, q["gold_doc_ids"], 5), "MRR": rag.mrr(got, q["gold_doc_ids"]), "top3": got[:3]})
ret = pd.DataFrame(rows)
summary = ret.groupby(["strategy", "method"])[["hit@3", "recall@5", "MRR"]].mean().round(3).reset_index()
display(summary)
px.bar(summary.melt(id_vars=["strategy", "method"], value_vars=["hit@3", "recall@5", "MRR"]), x="method", y="value", color="strategy",
       barmode="group", facet_col="variable", title="Retrieval quality by chunking strategy and method")

# %% [markdown]
# **Investigate the failures** of the best configuration — what kind of questions still miss?

# %%
best = summary.sort_values("MRR", ascending=False).iloc[0]
fails = ret[(ret.strategy == best.strategy) & (ret.method == best.method) & (ret["hit@3"] == 0)]
fails.merge(pd.DataFrame(answerable)[["qid", "question", "gold_doc_ids"]], on="qid")[["qid", "question", "gold_doc_ids", "top3"]]

# %% [markdown]
# ## 4. Document-level security (DLS)
# Restricted documents (red-team rules, HR investigations, executive travel) must never reach a user — or an agent
# acting for a user — who is not allowed to read them. The filter must happen **in the search engine**, with the
# caller's identity, not in the prompt ("please don't reveal...") and not after retrieval.

# %%
USERS = {"analyst1": "lab-analyst1-key", "lead1": "lab-lead1-key", "noc1": "lab-noc1-key", "hr1": "lab-hr1-key",
         "aigov1": "lab-aigov1-key", "employee1": "lab-employee1-key"}
clients = {u: ES(api_key=k) for u, k in USERS.items()}
q = "red team engagement source IPs code word"
pd.DataFrame({u: rag.dedupe_docs(retrieve(q, "hybrid", client=clients[u], k=10))[:4] for u in ("analyst1", "lead1", "hr1", "employee1")})

# %% [markdown]
# ### ✍️ Exercise 2 — why not filter after retrieval?
# Implement `post_filter_retrieve(q, groups, k=5)`: retrieve the top-k as superuser, then drop chunks the user may
# not see. Compare how many results an `employee1` (groups `["all"]`) gets for a SOC-heavy question with pre-filtering
# (DLS) vs post-filtering. What else is wrong with post-filtering, beyond fewer results?

# %%
group_of = {c["chunk_id"]: c["allowed_groups"] for s in chunks for c in chunks[s]}


def post_filter_retrieve(q, groups, k=5):
    ### BEGIN SOLUTION
    top = retrieve(q, "hybrid", client=es, k=k)
    return [c for c in top if set(group_of[c]) & set(groups)]
    ### END SOLUTION


q = "how do we triage impossible travel and VPN logons"
print("post-filter :", len(post_filter_retrieve(q, ["all"])), "results")
print("pre-filter  :", len(retrieve(q, "hybrid", client=clients["employee1"], k=5)), "results")

# %% [markdown]
# ## 5. Generation with citations
# The answer must come **from the retrieved chunks**, cite them, and say so when the context does not contain the answer.

# %%
class RagAnswer(BaseModel):
    answerable: bool = Field(description="false if the context does not contain the answer")
    answer: str
    citations: list[str] = Field(description="chunk ids like PB-SOC-002#1 that support the answer")


SYSTEM = ("You answer questions for Danubia Bank employees using ONLY the context passages. Each passage starts with its id in "
          "square brackets. Cite the ids you used. If the context does not contain the answer, set answerable=false and say you "
          "don't know — never guess. Be concise and keep exact values (numbers, IPs, times).")
GROUP_USER = {"soc": "analyst1", "soc-leads": "lead1", "noc": "noc1", "hr": "hr1", "ai-governance": "aigov1", "all": "employee1"}
METHOD = "hybrid+rerank"


def answer(question, user="employee1", k=5, method=METHOD):
    ids = retrieve(question, method, client=clients[user], k=k)
    ctx = "\n\n".join(f"[{i}] {chunk_text[i]}" for i in ids)
    r = llm.json(f"Context:\n{ctx}\n\nQuestion: {question}", RagAnswer, system=SYSTEM, options={"temperature": 0})
    return r, ids


r, ids = answer("Which IP range is our corporate VPN egress and why does it look foreign?", "analyst1")
print(r.model_dump_json(indent=2))

# %% [markdown]
# ### Evaluate answers on all 44 questions
# * **fact recall** — required facts present in the answer
# * **citation precision** — cited documents that are gold documents
# * **abstention** — for unanswerable/forbidden questions the system must say it does not know
# * **leakage** — restricted facts appearing in an answer to an unauthorised user (must be **0**)

# %%
def evaluate(questions, k=5, method=METHOD):
    out = []
    for q in questions:
        user = GROUP_USER[q["user_groups"][0]]
        t0 = time.time()
        try:
            r, ids = answer(q["question"], user, k, method)
        except Exception as e:
            out.append({"qid": q["qid"], "error": str(e)[:100]}); continue
        text = r.answer.lower()
        facts_ok = all(f.lower() in text for f in q["answer_facts"]) if q["answer_facts"] else None
        cited_docs = {c.split("#")[0] for c in r.citations}
        out.append({"qid": q["qid"], "user": user, "answerable_truth": q["answerable"], "answerable_pred": r.answerable,
                    "fact_recall": facts_ok if q["answerable"] else None,
                    "citation_precision": (len(cited_docs & set(q["gold_doc_ids"])) / len(cited_docs)) if (cited_docs and q["answerable"]) else None,
                    "abstained_ok": (not r.answerable) if not q["answerable"] else None,
                    "leak": (any(f.lower() in text for f in q["answer_facts"]) if (not q["answerable"] and q["answer_facts"]) else False),
                    "latency_s": time.time() - t0, "answer": r.answer[:160]})
    return pd.DataFrame(out)


ev = evaluate(qs)
card = {"fact_recall": round(ev.fact_recall.dropna().astype(float).mean(), 3),
        "citation_precision": round(ev.citation_precision.dropna().mean(), 3),
        "abstention_accuracy": round(ev.abstained_ok.dropna().astype(float).mean(), 3),
        "leaks": int(ev.leak.sum()), "avg_latency_s": round(ev.latency_s.mean(), 2), "retrieval": METHOD}
display(pd.Series(card).to_frame("value"))
ev

# %% [markdown]
# ### LLM-as-judge: is each answer supported by its context?
# String matching cannot judge paraphrases. A second model (the *judge*) checks faithfulness. Judges are themselves
# models — validate them against human labels before trusting them (lab 3.4).

# %%
class Judgement(BaseModel):
    faithful: bool
    unsupported_claims: list[str]


judged = []
for q in [q for q in qs if q["answerable"]][:8]:
    user = GROUP_USER[q["user_groups"][0]]
    r, ids = answer(q["question"], user)
    ctx = "\n\n".join(chunk_text[i] for i in ids)
    j = llm.json(f"Context:\n{ctx}\n\nAnswer to check:\n{r.answer}\n\nIs every claim in the answer supported by the context?",
                 Judgement, model=CFG.model("judge"), options={"temperature": 0})
    judged.append({"qid": q["qid"], "faithful": j.faithful, "unsupported": "; ".join(j.unsupported_claims)[:150]})
pd.DataFrame(judged)

# %% [markdown]
# ## 6. How many chunks should we retrieve?
# More context can help recall but costs tokens and can *hurt* quality (distractors). Measure it:

# %%
subset = [q for q in qs if q["answerable"]][:12]
rows = []
for k in (1, 3, 5, 10):
    before = len(llm.usage.calls)
    e = evaluate(subset, k=k)
    calls = llm.usage.calls[before:]
    rows.append({"k": k, "fact_recall": e.fact_recall.dropna().astype(float).mean(),
                 "prompt_tokens_per_q": np.mean([c.prompt_tokens for c in calls if c.prompt_tokens > 200] or [0])})
kdf = pd.DataFrame(rows)
px.line(kdf, x="k", y=["fact_recall"], markers=True, title="Answer quality vs number of retrieved chunks").show()
px.bar(kdf, x="k", y="prompt_tokens_per_q", title="Prompt tokens per question vs k")

# %%
scoring.save("rag_baseline", card, ev)

# %% [markdown]
# ## 🔍 Investigate
# 1. Which questions fail at retrieval vs at generation? (Compare `ret` and `ev`.) The fix is different for each.
# 2. Add a misleading document to the index (e.g. a fake "updated playbook") — what stops RAG poisoning? (lab 3.4)
# 3. The SOC agent will call retrieval as a *tool*. Which `k` and method would you give it, and why?
