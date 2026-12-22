"""labkit: lab plumbing shared by every notebook (paths, LLM and embedding switch).

Participants use it; they do not need to read it.
"""
from .checks import check
from .config import DATA_DIR, MODELS_DIR, OUTPUT_DIR, ROOT, get_settings
from .embeddings import HashingEmbeddings, get_embedder
from .llm import describe, get_chat_model, get_openai_client, model_name, provider

__all__ = [
    "ROOT", "DATA_DIR", "MODELS_DIR", "OUTPUT_DIR", "get_settings",
    "get_openai_client", "get_chat_model", "model_name", "provider", "describe",
    "get_embedder", "HashingEmbeddings", "check",
]
