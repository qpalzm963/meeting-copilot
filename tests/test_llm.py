"""Tests for :mod:`meeting_copilot.llm`.

Two layers:

- :class:`TestOllamaClient` — drives :class:`OllamaClient` through ``respx``
  HTTP mocks against the OpenAI-compatible chat endpoint. No real Ollama
  daemon involved; deterministic.
- :class:`TestRetry` — verifies the tenacity retry policy actually retries
  the right exception classes (and not the wrong ones).
- :class:`TestFactory` — settings → client routing.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import openai
import pytest
import respx

from meeting_copilot.config import Settings
from meeting_copilot.errors import LLMError, ProviderNotImplementedError
from meeting_copilot.llm import LLMClient, OllamaClient, get_llm_client
from meeting_copilot.llm.retry import _RETRYABLE_EXCEPTIONS, llm_retrying


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make tenacity retry without real wall-clock sleep.

    Phase 2 review #12 — the production policy is 1s/2s/4s exponential
    backoff, which makes the 5xx tests waste 4+ seconds each. Replace
    ``wait_exponential`` with ``wait_none`` for tests; the retry COUNT
    behaviour is identical, only the sleep duration changes.
    """
    import tenacity

    from meeting_copilot.llm import retry as retry_module

    monkeypatch.setattr(retry_module, "wait_exponential", lambda **_: tenacity.wait_none())


# --- fixtures ---------------------------------------------------------------


def _ok_response(body: dict[str, Any]) -> httpx.Response:
    """Build a 200 chat-completion response wrapping ``body`` as the assistant message."""
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "qwen2.5:14b-instruct",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(body, ensure_ascii=False),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }
    return httpx.Response(200, json=payload)


def _make_client() -> OllamaClient:
    return OllamaClient(
        base_url="http://test-ollama:11434/v1",
        model="qwen2.5:14b-instruct",
        timeout_s=5.0,
    )


# --- OllamaClient -----------------------------------------------------------


class TestOllamaClient:
    def test_construction_does_no_network_io(self) -> None:
        # If construction issued a request, the test would hang waiting on
        # the unreachable URL. We just need the object to come back.
        client = _make_client()
        assert client.model == "qwen2.5:14b-instruct"

    def test_from_settings_threads_fields(self) -> None:
        s = Settings(
            ollama_base_url="http://example:9999/v1",
            ollama_model="qwen2.5:7b-instruct",
        )
        c = OllamaClient.from_settings(s)
        assert c.model == "qwen2.5:7b-instruct"
        assert c._client.base_url == "http://example:9999/v1/"

    @respx.mock
    def test_complete_json_success(self) -> None:
        client = _make_client()
        body = {"summary_bullets": ["a", "b", "c"], "action_items": []}
        respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=_ok_response(body)
        )

        result = client.complete_json(system="sys", user="usr", json_schema={"type": "object"})
        assert result == body

    @respx.mock
    def test_complete_json_sends_json_mode_response_format(self) -> None:
        client = _make_client()
        body = {"summary_bullets": ["a", "b", "c"], "action_items": []}
        route = respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=_ok_response(body)
        )

        client.complete_json(system="sys", user="usr", json_schema={})

        # Inspect what was sent to Ollama.
        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body["response_format"] == {"type": "json_object"}
        assert sent_body["model"] == "qwen2.5:14b-instruct"
        assert sent_body["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
        ]
        assert sent_body["temperature"] == 0.0

    @respx.mock
    def test_complete_json_passes_temperature_and_max_tokens(self) -> None:
        client = _make_client()
        route = respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=_ok_response({"x": 1})
        )

        client.complete_json(
            system="s",
            user="u",
            json_schema={},
            max_tokens=128,
            temperature=0.7,
        )
        sent = json.loads(route.calls.last.request.content)
        assert sent["max_tokens"] == 128
        assert sent["temperature"] == 0.7

    @respx.mock
    def test_non_json_content_raises_llm_error(self) -> None:
        client = _make_client()
        bad_payload = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "x",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "not json at all!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=bad_payload)
        )

        with pytest.raises(LLMError, match="non-JSON"):
            client.complete_json(system="s", user="u", json_schema={})

    @respx.mock
    def test_non_object_json_raises_llm_error(self) -> None:
        """If Ollama somehow returns a JSON array/string/number, that's not a dict."""
        client = _make_client()
        bad_payload = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "x",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": '["array", "not", "object"]'},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=bad_payload)
        )

        with pytest.raises(LLMError, match="not an object"):
            client.complete_json(system="s", user="u", json_schema={})

    @respx.mock
    def test_empty_completion_raises_llm_error(self) -> None:
        client = _make_client()
        respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=_ok_response({})  # type: ignore[arg-type]  -- body is fine, will produce '{}'
        )
        # Replace with explicit empty content
        empty_payload = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "x",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": ""},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
        }
        respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=empty_payload)
        )
        with pytest.raises(LLMError, match="empty"):
            client.complete_json(system="s", user="u", json_schema={})

    @respx.mock
    def test_4xx_error_wrapped_as_llm_error_no_retry(self) -> None:
        """4xx (e.g. model not pulled) is non-retryable; surface directly."""
        client = _make_client()
        route = respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=httpx.Response(404, json={"error": {"message": "model not found"}})
        )
        with pytest.raises(LLMError):
            client.complete_json(system="s", user="u", json_schema={})
        # Critically: only ONE attempt — no retry on 4xx.
        assert route.call_count == 1

    @respx.mock
    def test_5xx_error_retries_then_raises(self) -> None:
        """500 is retryable; tenacity attempts 3 times before giving up."""
        client = _make_client()
        route = respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "server"}})
        )
        with pytest.raises(LLMError):
            client.complete_json(system="s", user="u", json_schema={})
        assert route.call_count == 3, "should retry transient 500s up to 3 attempts"

    @respx.mock
    def test_5xx_then_success(self) -> None:
        """If the second attempt succeeds, we return that result without raising."""
        client = _make_client()
        body = {"summary_bullets": ["a", "b", "c"], "action_items": []}
        route = respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(500, json={"error": {"message": "transient"}}),
                _ok_response(body),
            ]
        )
        result = client.complete_json(system="s", user="u", json_schema={})
        assert result == body
        assert route.call_count == 2

    @respx.mock
    def test_4xx_error_includes_response_body_in_message(self) -> None:
        """Phase 2 review #6: surface upstream message so operators can debug."""
        client = _make_client()
        respx.post("http://test-ollama:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                404,
                json={"error": {"message": "model 'qwen2.5:14b-instruct' not found"}},
            )
        )
        with pytest.raises(LLMError) as exc_info:
            client.complete_json(system="s", user="u", json_schema={})
        # The full error chain preserves details; the LLMError message itself
        # should also include the upstream body for log-only readers.
        assert "body=" in str(exc_info.value)
        assert "qwen2.5:14b-instruct" in str(exc_info.value)


# --- Retry policy ----------------------------------------------------------


class TestRetry:
    def test_retryable_set_only_contains_openai_classes(self) -> None:
        # Phase 2 review #4: the OpenAI SDK wraps all transport errors,
        # so listing httpx.* in _RETRYABLE_EXCEPTIONS would be dead code.
        assert openai.APIConnectionError in _RETRYABLE_EXCEPTIONS
        assert openai.APITimeoutError in _RETRYABLE_EXCEPTIONS
        assert openai.InternalServerError in _RETRYABLE_EXCEPTIONS
        assert all(issubclass(c, openai.APIError) for c in _RETRYABLE_EXCEPTIONS)

    def test_retryable_set_excludes_4xx_and_jsonerror(self) -> None:
        # 4xx (BadRequestError, NotFoundError) and JSON errors should NOT retry —
        # they need a different prompt or a different model, not a wait.
        assert openai.BadRequestError not in _RETRYABLE_EXCEPTIONS
        assert openai.NotFoundError not in _RETRYABLE_EXCEPTIONS
        assert json.JSONDecodeError not in _RETRYABLE_EXCEPTIONS

    def test_retrying_object_has_3_attempts(self) -> None:
        retrying = llm_retrying()
        # tenacity exposes the stop strategy on the Retrying instance.
        assert retrying.stop.max_attempt_number == 3  # type: ignore[union-attr]


# --- Factory ----------------------------------------------------------------


class TestFactory:
    def test_ollama_provider_returns_ollama_client(self) -> None:
        s = Settings(llm_provider="ollama")
        c = get_llm_client(s)
        assert isinstance(c, OllamaClient)
        # Structural check via static type — anything wrong here would fail mypy.
        client: LLMClient = c
        assert client is not None

    def test_anthropic_provider_raises_provider_not_implemented(self) -> None:
        s = Settings(llm_provider="anthropic")
        with pytest.raises(ProviderNotImplementedError, match="reserved"):
            get_llm_client(s)

    def test_openai_provider_raises_provider_not_implemented(self) -> None:
        s = Settings(llm_provider="openai")
        with pytest.raises(ProviderNotImplementedError, match="reserved"):
            get_llm_client(s)
