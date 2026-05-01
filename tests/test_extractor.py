"""Tests for :mod:`meeting_copilot.extractor.meeting_notes`.

The extractor is a 3-step pipeline (call → validate → optional self-correct).
Tests cover each path:

- Happy path: first response valid → return
- One self-correction succeeds → return (logs warning)
- Both attempts fail → raise ExtractionError
- LLM transport error: propagated unchanged
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from meeting_copilot.errors import ExtractionError, LLMError
from meeting_copilot.extractor import extract_meeting_notes
from meeting_copilot.llm import OllamaClient
from meeting_copilot.llm.base import LLMClient
from meeting_copilot.models import MeetingNotes, Transcript


class FakeLLMClient:
    """Returns canned responses in order; records the calls it received."""

    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "json_schema": json_schema,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise AssertionError("FakeLLMClient called more times than responses provided")
        next_response = self._responses.pop(0)
        if isinstance(next_response, Exception):
            raise next_response
        return next_response


@pytest.fixture
def transcript() -> Transcript:
    return Transcript(
        text=(
            "今天會議重點：第一，下週五前要完成登入 API，請小明負責。"
            "第二，行銷預算還在等主管回覆。第三，下個月要做整合測試。"
        ),
        language="zh",
        duration_seconds=42.0,
    )


@pytest.fixture
def valid_notes_dict() -> dict[str, Any]:
    return {
        "summary_bullets": [
            "下週五前要完成登入 API",
            "行銷預算尚在等主管回覆",
            "下個月開始整合測試",
        ],
        "action_items": [
            {"owner": "小明", "task": "完成登入 API", "due_date": "下週五前"},
            {"owner": "未指派", "task": "等待主管回覆", "due_date": "TBD"},
        ],
        "language": "zh-Hant",
    }


# --- structural ------------------------------------------------------------


class TestProtocolConformance:
    def test_fake_satisfies_llmclient_structurally(self, valid_notes_dict: dict[str, Any]) -> None:
        # mypy enforces this at type-check time; runtime confirms it works
        # by passing the fake into a function typed as LLMClient.
        client: LLMClient = FakeLLMClient([valid_notes_dict])

        def _drive(c: LLMClient) -> dict[str, Any]:
            return c.complete_json(system="s", user="u", json_schema={})

        result = _drive(client)
        assert result == valid_notes_dict


# --- happy path ------------------------------------------------------------


class TestHappyPath:
    def test_returns_meeting_notes_on_first_attempt(
        self, transcript: Transcript, valid_notes_dict: dict[str, Any]
    ) -> None:
        client = FakeLLMClient([valid_notes_dict])
        notes = extract_meeting_notes(transcript, client)

        assert isinstance(notes, MeetingNotes)
        assert len(notes.summary_bullets) == 3
        assert notes.action_items[0].owner == "小明"
        assert len(client.calls) == 1, "happy path must not retry"

    def test_call_carries_transcript_and_schema(
        self, transcript: Transcript, valid_notes_dict: dict[str, Any]
    ) -> None:
        client = FakeLLMClient([valid_notes_dict])
        extract_meeting_notes(transcript, client)

        first = client.calls[0]
        assert "今天會議重點" in first["user"]
        assert "summary_bullets" in first["json_schema"]["properties"]
        # System prompt embeds the schema and example.
        assert "繁體中文" in first["system"] or "Traditional Chinese" in first["system"]

    def test_call_pins_max_tokens_and_temperature_explicitly(
        self, transcript: Transcript, valid_notes_dict: dict[str, Any]
    ) -> None:
        """Phase 2 review #1: extractor's policy is explicit, not relying on Protocol defaults."""
        client = FakeLLMClient([valid_notes_dict])
        extract_meeting_notes(transcript, client)
        call = client.calls[0]
        assert call["max_tokens"] == 4096
        assert call["temperature"] == 0.0

    def test_does_not_mutate_transcript(
        self, transcript: Transcript, valid_notes_dict: dict[str, Any]
    ) -> None:
        """Phase 2 review #16: transcript is frozen, but lock the contract anyway."""
        snapshot = transcript.model_dump()
        client = FakeLLMClient([valid_notes_dict])
        extract_meeting_notes(transcript, client)
        assert transcript.model_dump() == snapshot


# --- self-correction -------------------------------------------------------


class TestSelfCorrection:
    def test_invalid_then_valid_returns_corrected_notes(
        self, transcript: Transcript, valid_notes_dict: dict[str, Any]
    ) -> None:
        # First response is missing summary_bullets entirely.
        bad = {"action_items": [], "language": "zh-Hant"}
        client = FakeLLMClient([bad, valid_notes_dict])

        notes = extract_meeting_notes(transcript, client)
        assert isinstance(notes, MeetingNotes)
        assert len(client.calls) == 2

    def test_correction_call_includes_previous_output_and_error(
        self, transcript: Transcript, valid_notes_dict: dict[str, Any]
    ) -> None:
        # Bad first attempt: too many summary bullets (>7 violates max_length).
        bad = {"summary_bullets": [f"bullet {i}" for i in range(8)], "action_items": []}
        client = FakeLLMClient([bad, valid_notes_dict])

        extract_meeting_notes(transcript, client)
        second_call = client.calls[1]
        assert "<previous_response>" in second_call["user"]
        assert "<validation_error>" in second_call["user"]
        # The bad output should be visible in the correction prompt for the model.
        assert "bullet 0" in second_call["user"]

    def test_correction_call_reuses_same_system_prompt(
        self, transcript: Transcript, valid_notes_dict: dict[str, Any]
    ) -> None:
        bad = {"action_items": []}
        client = FakeLLMClient([bad, valid_notes_dict])
        extract_meeting_notes(transcript, client)

        # System prompt should be byte-for-byte identical between the two calls.
        assert client.calls[0]["system"] == client.calls[1]["system"]


# --- terminal failures ----------------------------------------------------


class TestTerminalFailures:
    def test_two_validation_failures_raise_extraction_error(self, transcript: Transcript) -> None:
        # Both responses fail validation: too many summary bullets (>7).
        bad1 = {"summary_bullets": [f"b{i}" for i in range(10)], "action_items": []}
        bad2 = {"summary_bullets": [f"c{i}" for i in range(9)], "action_items": []}
        client = FakeLLMClient([bad1, bad2])

        with pytest.raises(ExtractionError, match="self-correction") as exc_info:
            extract_meeting_notes(transcript, client)

        # Cause should be a ValidationError for the second response.
        assert isinstance(exc_info.value.__cause__, ValidationError)
        assert len(client.calls) == 2

    def test_llm_error_propagates_unchanged(self, transcript: Transcript) -> None:
        client = FakeLLMClient([LLMError("ollama is down")])
        with pytest.raises(LLMError, match="down"):
            extract_meeting_notes(transcript, client)
        assert len(client.calls) == 1, "LLMError must NOT trigger self-correction"

    def test_llm_error_on_correction_attempt_propagates(self, transcript: Transcript) -> None:
        # First attempt fails validation, correction attempt fails network.
        bad = {"action_items": []}
        client = FakeLLMClient([bad, LLMError("connection refused")])
        with pytest.raises(LLMError, match="connection refused"):
            extract_meeting_notes(transcript, client)
        assert len(client.calls) == 2


# --- Real-Ollama integration -----------------------------------------------


@pytest.mark.integration
class TestExtractWithRealOllama:
    """Smoke test against a live Ollama daemon.

    Skipped by default. Run with::

        uv run pytest -m integration tests/test_extractor.py

    Pre-conditions:
    - ``ollama serve`` running on ``localhost:11434``
    - the configured ``OLLAMA_MODEL`` (default ``qwen2.5:14b-instruct``) pulled

    The test asserts that a hand-written transcript flows through the real
    Ollama daemon, the LLM produces schema-valid JSON, and the extractor
    parses it into ``MeetingNotes``. We deliberately don't assert on
    specific bullet wording (the LLM is non-deterministic at temperature 0
    across model versions); we lock in only the structural contract.
    """

    @pytest.fixture
    def real_client(self) -> OllamaClient:
        import socket

        from meeting_copilot.config import Settings
        from meeting_copilot.llm import OllamaClient

        # Skip if Ollama isn't reachable on localhost:11434.
        try:
            with socket.create_connection(("localhost", 11434), timeout=1):
                pass
        except OSError:
            pytest.skip("Ollama daemon not reachable on localhost:11434")

        return OllamaClient.from_settings(Settings())

    def test_real_ollama_produces_valid_meeting_notes(
        self, real_client: OllamaClient, transcript: Transcript
    ) -> None:
        notes = extract_meeting_notes(transcript, real_client)
        assert isinstance(notes, MeetingNotes)
        assert len(notes.summary_bullets) >= 1
        # The transcript names 小明; assert the extractor surfaced him as an owner
        # somewhere — this is the cheapest "the LLM actually paid attention" signal.
        if notes.action_items:
            owners = {item.owner for item in notes.action_items}
            assert "小明" in owners or "未指派" in owners
