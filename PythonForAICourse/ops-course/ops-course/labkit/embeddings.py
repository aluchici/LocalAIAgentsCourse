"""Embedding models behind one function: ``get_embedder()``.

Returns a LangChain ``Embeddings`` object (``embed_documents`` / ``embed_query``),
so it plugs straight into vector stores. Select with ``EMBED_PROVIDER``:

* ``sentence_transformers`` - small local model, loaded from EMBED_MODEL_PATH
  (pre-cached offline by the lab image; no internet needed at runtime)
* ``ollama``  - e.g. ``nomic-embed-text`` served by Ollama
* ``openai``  - embedding model on the OpenAI-compatible endpoint
* ``hashing`` - no model at all: hashed word/bigram vectors. Keyword-level only,
  but always available. Used automatically if the local model is missing.
"""
from __future__ import annotations

import hashlib
import math
import re
import warnings
from pathlib import Path

from langchain_core.embeddings import Embeddings

from .config import get_settings

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_.\-/]*")


def hashing_vector(text: str, dim: int = 384) -> list[float]:
    """Deterministic bag-of-words + bigram vector, L2-normalised."""
    toks = _TOKEN.findall(text.lower())
    feats = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    vec = [0.0] * dim
    for f in feats:
        h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
        vec[h % dim] += 1.0 if (h >> 63) == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [hashing_vector(t, self.dim) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return hashing_vector(text, self.dim)


class LocalSentenceTransformerEmbeddings(Embeddings):
    def __init__(self, path: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(path, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True,
                                 batch_size=32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embedder() -> Embeddings:
    s = get_settings()
    p = s.embed_provider
    if p == "sentence_transformers":
        if Path(s.embed_model_path).exists():
            return LocalSentenceTransformerEmbeddings(s.embed_model_path)
        warnings.warn(f"Embedding model not found at {s.embed_model_path}; "
                      "falling back to keyword-level 'hashing' embeddings. "
                      "Run scripts/check_env.py for details.")
        return HashingEmbeddings()
    if p == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=s.ollama_embed_model, base_url=s.ollama_base_url)
    if p == "openai":
        from langchain_openai import OpenAIEmbeddings

        from .llm import _http_client

        return OpenAIEmbeddings(model=s.openai_embed_model, base_url=s.openai_base_url,
                                api_key=s.openai_api_key,
                                http_client=_http_client(s.openai_ca_bundle),
                                check_embedding_ctx_length=False)
    if p == "hashing":
        return HashingEmbeddings()
    raise ValueError(f"Unknown EMBED_PROVIDER={p!r}")
