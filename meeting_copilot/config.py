"""Application settings loaded from environment / .env.

All configuration flows through a single ``Settings`` instance built by
``get_settings()``. The function is cached so subsequent calls return the
same instance — avoid mutating settings; instead, override env vars and
clear the cache (``get_settings.cache_clear()``) in tests.

Environment variables override ``.env`` values, which override defaults.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "anthropic", "openai"]
"""Supported LLM provider identifiers.

Only ``ollama`` is implemented in the MVP. ``anthropic`` and ``openai`` are
reserved for a future cloud-fallback phase; selecting them today raises
``ConfigError`` from the LLM factory.
"""

STTComputeType = Literal["int8", "int8_float16", "float16", "float32"]
"""``faster-whisper`` compute_type values.

Default ``int8`` for CPU inference on Apple Silicon — fast and memory-efficient
with negligible quality loss for the ``large-v3-turbo`` model.
"""


class Settings(BaseSettings):
    """Runtime configuration, populated from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM ---
    llm_provider: LLMProvider = Field(
        default="ollama",
        description="Which LLM backend to use. MVP supports only 'ollama'.",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Ollama's OpenAI-compatible endpoint.",
    )
    ollama_model: str = Field(
        default="qwen2.5:14b-instruct",
        description="Ollama model tag. Adjust by hardware tier (see README).",
    )

    # --- STT ---
    stt_model: str = Field(
        default="large-v3-turbo",
        description="faster-whisper model identifier. 'medium' for 8GB machines.",
    )
    stt_compute_type: STTComputeType = Field(
        default="int8",
        description="faster-whisper compute_type. 'int8' is best for CPU.",
    )

    # --- Misc ---
    language: str = Field(
        default="zh",
        description="ISO 639-1 hint for Whisper (zh / en / ja / ...). 'zh' covers Mandarin.",
    )
    log_level: str = Field(
        default="INFO",
        description="Root logger level (DEBUG / INFO / WARNING / ERROR).",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide :class:`Settings` instance.

    Cached so callers can invoke this freely. In tests, call
    ``get_settings.cache_clear()`` after mutating environment variables.
    """
    return Settings()
