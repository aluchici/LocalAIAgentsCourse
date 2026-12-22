"""One switch for every LLM call in the course.

    from labkit import get_openai_client, get_chat_model, model_name

* ``get_openai_client()`` returns a raw ``openai.OpenAI`` client (module 2.4).
  All three providers speak the OpenAI-compatible protocol: Ollama exposes it at
  ``/v1``, the bank gateway is OpenAI-compatible, and the rehearsal ``mock`` model
  is served by the lab mock services.
* ``get_chat_model()`` returns a LangChain chat model (modules 2.5 - 2.7).

Select the backend with ``LLM_PROVIDER`` in ``.env`` (mock | ollama | openai).
"""
from __future__ import annotations

import httpx

from .config import get_settings


def provider() -> str:
    return get_settings().llm_provider


def _openai_compat() -> tuple[str, str, str, str]:
    """Return (base_url, api_key, model, ca_bundle) for the active provider."""
    s = get_settings()
    if s.llm_provider == "mock":
        return f"{s.lab_api_url.rstrip('/')}/v1", s.lab_api_token, "mock-ops-1", ""
    if s.llm_provider == "ollama":
        return f"{s.ollama_base_url.rstrip('/')}/v1", "ollama", s.ollama_model, ""
    if s.llm_provider == "openai":
        if not s.openai_base_url:
            raise RuntimeError("LLM_PROVIDER=openai but OPENAI_BASE_URL is empty in .env")
        return s.openai_base_url, s.openai_api_key, s.openai_model, s.openai_ca_bundle
    raise ValueError(f"Unknown LLM_PROVIDER={s.llm_provider!r} (use mock, ollama or openai)")


def model_name() -> str:
    return _openai_compat()[2]


def _http_client(ca_bundle: str) -> httpx.Client | None:
    # TLS verification stays ON. A corporate CA bundle is passed explicitly.
    return httpx.Client(verify=ca_bundle, timeout=120) if ca_bundle else None


def get_openai_client():
    """Raw OpenAI SDK client pointed at the active provider."""
    from openai import OpenAI

    base_url, api_key, _, ca = _openai_compat()
    return OpenAI(base_url=base_url, api_key=api_key, http_client=_http_client(ca),
                  timeout=120, max_retries=1)


def get_chat_model(temperature: float = 0.0, **kwargs):
    """LangChain chat model for the active provider."""
    s = get_settings()
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        if "max_tokens" in kwargs:   # Ollama's name for the output-length cap
            kwargs["num_predict"] = kwargs.pop("max_tokens")
        return ChatOllama(model=s.ollama_model, base_url=s.ollama_base_url,
                          temperature=temperature, **kwargs)
    from langchain_openai import ChatOpenAI

    base_url, api_key, model, ca = _openai_compat()
    return ChatOpenAI(model=model, base_url=base_url, api_key=api_key,
                      temperature=temperature, http_client=_http_client(ca),
                      timeout=120, max_retries=1, **kwargs)


def describe() -> str:
    base_url, _, model, _ = _openai_compat()
    return f"provider={provider()} model={model} endpoint={base_url}"
