"""RAG building blocks for module 1.4 (and the playbook retriever used by the SOC agents)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .config import CFG, DATA, MODELS_DIR


def load_kb() -> list[dict]:
    docs = []
    for f in sorted((DATA / "kb").glob("*.md")):
        text = f.read_text(encoding="utf-8")
        _, fm, body = text.split("---", 2)
        meta = {k.strip(): json.loads(v.strip()) for k, v in (line.split(":", 1) for line in fm.strip().splitlines())}
        meta["body"] = body.strip()
        docs.append(meta)
    return docs


def load_eval() -> list[dict]:
    return [json.loads(x) for x in (DATA / "rag" / "eval_questions.jsonl").read_text().splitlines() if x.strip()]


# ----------------------------------------------------------------------------- chunking
def chunk_fixed(doc: dict, size: int = 120, overlap: int = 20) -> list[dict]:
    """Fixed-size chunks of `size` words with `overlap` words of overlap."""
    words = doc["body"].split()
    out, i, n = [], 0, 0
    while i < len(words):
        piece = " ".join(words[i:i + size])
        out.append(_chunk(doc, n, piece, section=None))
        n += 1
        i += max(1, size - overlap)
    return out


def chunk_by_heading(doc: dict, max_words: int = 250) -> list[dict]:
    """Split on markdown headings; long sections are split further. Each chunk carries its heading path."""
    sections, cur, head = [], [], doc["title"]
    for line in doc["body"].splitlines():
        if re.match(r"^#{1,4} ", line):
            if cur:
                sections.append((head, "\n".join(cur)))
            head, cur = line.lstrip("# ").strip(), [line]
        else:
            cur.append(line)
    if cur:
        sections.append((head, "\n".join(cur)))
    out, n = [], 0
    for head, text in sections:
        words = text.split()
        if len(words) < 8:
            continue
        for i in range(0, len(words), max_words):
            out.append(_chunk(doc, n, " ".join(words[i:i + max_words]), section=head))
            n += 1
    return out


def _chunk(doc, n, text, section):
    prefix = f"{doc['title']}" + (f" > {section}" if section and section != doc["title"] else "")
    return {"chunk_id": f"{doc['doc_id']}#{n}", "doc_id": doc["doc_id"], "title": doc["title"], "section": section,
            "text": text, "context_text": f"[{prefix}]\n{text}", "allowed_groups": doc["allowed_groups"],
            "classification": doc["classification"], "type": doc["type"]}


# ----------------------------------------------------------------------------- fusion + metrics
def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank(d))."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def dedupe_docs(chunk_ids: list[str]) -> list[str]:
    seen, out = set(), []
    for c in chunk_ids:
        d = c.split("#")[0]
        if d not in seen:
            seen.add(d); out.append(d)
    return out


def recall_at_k(retrieved_docs: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return float("nan")
    return len(set(retrieved_docs[:k]) & set(gold)) / len(set(gold))


def hit_at_k(retrieved_docs, gold, k) -> float:
    if not gold:
        return float("nan")
    return 1.0 if set(retrieved_docs[:k]) & set(gold) else 0.0


def mrr(retrieved_docs: list[str], gold: list[str]) -> float:
    if not gold:
        return float("nan")
    for i, d in enumerate(retrieved_docs, 1):
        if d in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_docs, gold, k) -> float:
    if not gold:
        return float("nan")
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(retrieved_docs[:k], 1) if d in gold)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return dcg / idcg


# ----------------------------------------------------------------------------- reranking
class CrossEncoderReranker:
    """BAAI/bge-reranker-base from models/hf (downloaded by scripts/download_models.py).
    Uses the GPU if torch sees one.  Falls back to Hugging Face hub download if not present locally."""

    def __init__(self, repo: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        repo = repo or CFG.hf_models["reranker"]
        local = MODELS_DIR / "hf" / repo.replace("/", "__")
        src = str(local) if local.exists() else repo
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(src)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()
        self.torch = torch

    def score(self, query: str, passages: list[str], batch: int = 16) -> list[float]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(passages), batch):
                enc = self.tok([query] * len(passages[i:i + batch]), passages[i:i + batch], padding=True, truncation=True,
                               max_length=512, return_tensors="pt").to(self.device)
                out += self.model(**enc).logits.view(-1).float().cpu().tolist()
        return out


class LLMReranker:
    """Fallback reranker: ask a small LLM to grade relevance 0-3 for each passage (slower, no extra download)."""

    def __init__(self, llm, model: str | None = None):
        self.llm, self.model = llm, model or CFG.model("small")

    def score(self, query: str, passages: list[str]) -> list[float]:
        schema = {"type": "object", "properties": {"scores": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 3}}},
                  "required": ["scores"]}
        listing = "\n\n".join(f"[{i}] {p[:600]}" for i, p in enumerate(passages))
        prompt = (f"Question: {query}\n\nPassages:\n{listing}\n\nFor each passage give a relevance grade: 3 = directly answers, "
                  f"2 = related, 1 = marginal, 0 = irrelevant. Return {{\"scores\": [...]}} with exactly {len(passages)} integers.")
        res = self.llm.json(prompt, schema, model=self.model, options={"temperature": 0})
        s = res["scores"] + [0] * len(passages)
        return [float(x) for x in s[:len(passages)]]


def get_reranker(llm=None):
    try:
        return CrossEncoderReranker()
    except Exception as e:
        print(f"(cross-encoder unavailable: {type(e).__name__}: {str(e)[:80]} -> using LLM reranker)")
        return LLMReranker(llm)
