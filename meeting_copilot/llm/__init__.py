"""LLM backend package.

Public surface:
- :class:`~meeting_copilot.llm.base.LLMClient` — the Protocol every backend implements.
- :class:`~meeting_copilot.llm.ollama_client.OllamaClient` — local Ollama backend.
- :func:`get_llm_client` — settings-driven factory; preferred entry point.
"""

from __future__ import annotations

from meeting_copilot.config import Settings
from meeting_copilot.errors import ConfigError, ProviderNotImplementedError
from meeting_copilot.llm.base import LLMClient
from meeting_copilot.llm.ollama_client import OllamaClient


def get_llm_client(settings: Settings) -> LLMClient:
    """Return the LLM client configured by ``settings``.

    Phase 2 only ships :class:`OllamaClient`. Selecting ``"anthropic"`` or
    ``"openai"`` raises :class:`ProviderNotImplementedError` — those are
    reserved for a future cloud-fallback phase. ``ConfigError`` is reserved
    for genuinely-malformed configuration (e.g. unknown provider literal).
    """
    provider = settings.llm_provider
    if provider == "ollama":
        return OllamaClient.from_settings(settings)
    if provider in ("anthropic", "openai"):
        raise ProviderNotImplementedError(
            f"LLM provider {provider!r} is reserved for a future phase; "
            "use 'ollama' for now or implement the client first."
        )
    # Unreachable when LLM_PROVIDER goes through Settings validation,
    # but a defensive branch is cheap and helps fuzzers.
    raise ConfigError(f"Unknown LLM provider: {provider!r}")  # pragma: no cover


__all__ = ["LLMClient", "OllamaClient", "get_llm_client"]
