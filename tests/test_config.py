"""Tests for :mod:`meeting_copilot.config`.

Verifies:
- defaults are sensible (qwen2.5:14b-instruct, large-v3-turbo, ollama provider)
- environment variables override defaults
- :func:`get_settings` is cached
- invalid ``llm_provider`` values are rejected by Pydantic
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from meeting_copilot.config import Settings, get_settings


class TestDefaults:
    def test_default_llm_provider_is_ollama(self) -> None:
        s = Settings()
        assert s.llm_provider == "ollama"

    def test_default_ollama_model_is_qwen_14b(self) -> None:
        s = Settings()
        assert s.ollama_model == "qwen2.5:14b-instruct"

    def test_default_ollama_base_url_points_at_localhost(self) -> None:
        s = Settings()
        assert s.ollama_base_url == "http://localhost:11434/v1"

    def test_default_stt_model_is_large_v3_turbo(self) -> None:
        s = Settings()
        assert s.stt_model == "large-v3-turbo"

    def test_default_stt_compute_type_is_int8(self) -> None:
        s = Settings()
        assert s.stt_compute_type == "int8"

    def test_default_language_is_zh(self) -> None:
        s = Settings()
        assert s.language == "zh"


class TestEnvOverrides:
    def test_ollama_model_can_be_overridden(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
        s = Settings()
        assert s.ollama_model == "qwen2.5:7b-instruct"

    def test_stt_model_can_be_overridden(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("STT_MODEL", "medium")
        s = Settings()
        assert s.stt_model == "medium"

    def test_language_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LANGUAGE", "en")
        s = Settings()
        assert s.language == "en"

    def test_env_vars_are_case_insensitive(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # SettingsConfigDict is configured with case_sensitive=False
        monkeypatch.setenv("ollama_model", "qwen2.5:32b-instruct")
        s = Settings()
        assert s.ollama_model == "qwen2.5:32b-instruct"


class TestValidation:
    def test_unknown_llm_provider_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "huggingface")
        with pytest.raises(ValidationError):
            Settings()

    def test_unknown_compute_type_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("STT_COMPUTE_TYPE", "fp4")
        with pytest.raises(ValidationError):
            Settings()


class TestGetSettings:
    def test_get_settings_returns_settings_instance(self) -> None:
        assert isinstance(get_settings(), Settings)

    def test_get_settings_is_cached(self) -> None:
        a = get_settings()
        b = get_settings()
        assert a is b

    def test_cache_clear_returns_fresh_instance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        first = get_settings()
        monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
        get_settings.cache_clear()
        second = get_settings()
        assert first is not second
        assert second.ollama_model == "qwen2.5:7b-instruct"
