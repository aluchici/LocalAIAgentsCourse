"""Course-wide settings: paths and environment configuration.

Every notebook and script finds the course root by walking up from the current
directory until it sees ``pyproject.toml`` next to a ``labkit`` folder, then
loads ``.env`` from there. Environment variables always win over ``.env``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def find_course_root(start: Path | None = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "labkit").is_dir() and (p / "pyproject.toml").exists():
            return p
    # Fall back to the package location (installed with pip install -e .)
    return Path(__file__).resolve().parent.parent


ROOT = find_course_root()
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"

load_dotenv(ROOT / ".env", override=False)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _path(value: str) -> str:
    """Resolve paths in .env relative to the course root."""
    if not value:
        return ""
    p = Path(value)
    return str(p if p.is_absolute() else (ROOT / p).resolve())


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    ollama_base_url: str
    ollama_model: str
    openai_base_url: str
    openai_model: str
    openai_api_key: str
    openai_ca_bundle: str
    embed_provider: str
    embed_model_path: str
    ollama_embed_model: str
    openai_embed_model: str
    lab_api_url: str
    lab_api_https_url: str
    lab_api_token: str
    lab_ca_bundle: str


def get_settings() -> Settings:
    """Read settings fresh each call, so notebooks pick up os.environ changes."""
    lab_url = _env("LAB_API_URL", "http://localhost:8000")
    return Settings(
        llm_provider=_env("LLM_PROVIDER", "mock").lower(),
        ollama_base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=_env("OLLAMA_MODEL", "qwen2.5:3b"),
        openai_base_url=_env("OPENAI_BASE_URL", ""),
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        openai_api_key=_env("OPENAI_API_KEY", ""),
        openai_ca_bundle=_path(_env("OPENAI_CA_BUNDLE", "")),
        embed_provider=_env("EMBED_PROVIDER", "sentence_transformers").lower(),
        embed_model_path=_path(_env("EMBED_MODEL_PATH", "./models/all-MiniLM-L6-v2")),
        ollama_embed_model=_env("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        openai_embed_model=_env("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
        lab_api_url=lab_url,
        lab_api_https_url=_env("LAB_API_HTTPS_URL", "https://localhost:8443"),
        lab_api_token=_env("LAB_API_TOKEN", "lab-token-change-me"),
        lab_ca_bundle=_path(_env("LAB_CA_BUNDLE", "./certs/lab-ca.pem")),
    )
