"""Tests for :mod:`meeting_copilot.pipeline`.

The pipeline is purely orchestration — STT and LLM are injected. Tests
use small fakes (no network, no model loading) to verify:

- both stages run in order
- progress callbacks fire at the right time
- domain errors propagate unchanged
- when ``stt_engine`` / ``llm_client`` are omitted, the pipeline builds
  defaults from settings (covered via monkeypatch on the factories)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from meeting_copilot.config import Settings
from meeting_copilot.errors import ExtractionError, LLMError, STTError
from meeting_copilot.models import ActionItem, MeetingNotes, Segment, Transcript
from meeting_copilot.pipeline import run_pipeline

# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class _FakeSTT:
    def __init__(
        self,
        result: Transcript | Exception,
        emit_segments: list[Segment] | None = None,
    ) -> None:
        self._result = result
        self._emit_segments = emit_segments or []
        self.calls: list[dict[str, Any]] = []

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        on_segment: Callable[[Segment], None] | None = None,
    ) -> Transcript:
        self.calls.append({"audio_path": audio_path, "language": language})
        if isinstance(self._result, Exception):
            raise self._result
        if on_segment is not None:
            for seg in self._emit_segments:
                on_segment(seg)
        return self._result


class _FakeLLM:
    def __init__(self, result: dict[str, Any] | Exception) -> None:
        self._result = result
        self.call_count = 0

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.call_count += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


@pytest.fixture
def settings() -> Settings:
    # Override LANGUAGE to a known value so we can assert it threads through.
    return Settings(language="zh")


@pytest.fixture
def transcript() -> Transcript:
    return Transcript(
        text="今天會議重點。請小明完成 API。",
        language="zh",
        duration_seconds=12.0,
        segments=[
            Segment(id=0, start=0.0, end=6.0, text="今天會議重點。"),
            Segment(id=1, start=6.0, end=12.0, text="請小明完成 API。"),
        ],
    )


@pytest.fixture
def valid_notes_dict() -> dict[str, Any]:
    return {
        "summary_bullets": ["重點一", "重點二"],
        "action_items": [
            {"owner": "小明", "task": "完成 API", "due_date": "2026-05-15"},
        ],
        "language": "zh-Hant",
    }


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    path = tmp_path / "meeting.mp3"
    path.write_bytes(b"fake audio")
    return path


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------


class TestHappyPath:
    def test_returns_transcript_and_notes(
        self,
        settings: Settings,
        transcript: Transcript,
        valid_notes_dict: dict[str, Any],
        audio: Path,
    ) -> None:
        stt = _FakeSTT(transcript)
        llm = _FakeLLM(valid_notes_dict)

        result_transcript, result_notes = run_pipeline(
            audio_path=audio,
            settings=settings,
            stt_engine=stt,
            llm_client=llm,
        )
        assert result_transcript is transcript
        assert isinstance(result_notes, MeetingNotes)
        assert result_notes.action_items == [
            ActionItem(owner="小明", task="完成 API", due_date="2026-05-15")
        ]

    def test_stt_receives_language_from_settings(
        self,
        settings: Settings,
        transcript: Transcript,
        valid_notes_dict: dict[str, Any],
        audio: Path,
    ) -> None:
        stt = _FakeSTT(transcript)
        llm = _FakeLLM(valid_notes_dict)

        run_pipeline(audio_path=audio, settings=settings, stt_engine=stt, llm_client=llm)
        assert stt.calls[0]["language"] == "zh"

    def test_empty_language_setting_passes_none_to_stt(
        self,
        transcript: Transcript,
        valid_notes_dict: dict[str, Any],
        audio: Path,
    ) -> None:
        s = Settings(language="")  # explicit "no hint"
        stt = _FakeSTT(transcript)
        llm = _FakeLLM(valid_notes_dict)

        run_pipeline(audio_path=audio, settings=s, stt_engine=stt, llm_client=llm)
        assert stt.calls[0]["language"] is None


# ---------------------------------------------------------------------------
# progress callbacks
# ---------------------------------------------------------------------------


class TestProgressCallbacks:
    def test_on_stt_segment_fires_for_each_segment(
        self,
        settings: Settings,
        transcript: Transcript,
        valid_notes_dict: dict[str, Any],
        audio: Path,
    ) -> None:
        stt = _FakeSTT(transcript, emit_segments=list(transcript.segments))
        llm = _FakeLLM(valid_notes_dict)

        seen: list[Segment] = []
        run_pipeline(
            audio_path=audio,
            settings=settings,
            stt_engine=stt,
            llm_client=llm,
            on_stt_segment=seen.append,
        )
        assert [s.id for s in seen] == [0, 1]

    def test_on_extraction_start_fires_after_stt_before_llm(
        self,
        settings: Settings,
        transcript: Transcript,
        valid_notes_dict: dict[str, Any],
        audio: Path,
    ) -> None:
        events: list[str] = []

        class _OrderedSTT(_FakeSTT):
            def transcribe(self, *args: Any, **kwargs: Any) -> Transcript:
                events.append("stt")
                return super().transcribe(*args, **kwargs)

        class _OrderedLLM(_FakeLLM):
            def complete_json(self, **kwargs: Any) -> dict[str, Any]:
                events.append("llm")
                return super().complete_json(**kwargs)

        stt = _OrderedSTT(transcript)
        llm = _OrderedLLM(valid_notes_dict)

        def _on_start() -> None:
            events.append("extract_start")

        run_pipeline(
            audio_path=audio,
            settings=settings,
            stt_engine=stt,
            llm_client=llm,
            on_extraction_start=_on_start,
        )
        assert events == ["stt", "extract_start", "llm"]


# ---------------------------------------------------------------------------
# error propagation
# ---------------------------------------------------------------------------


class TestErrors:
    def test_stt_error_propagates(
        self,
        settings: Settings,
        valid_notes_dict: dict[str, Any],
        audio: Path,
    ) -> None:
        stt = _FakeSTT(STTError("audio is corrupt"))
        llm = _FakeLLM(valid_notes_dict)
        with pytest.raises(STTError, match="corrupt"):
            run_pipeline(audio_path=audio, settings=settings, stt_engine=stt, llm_client=llm)
        # LLM should not have been called.
        assert llm.call_count == 0

    def test_llm_error_propagates(
        self,
        settings: Settings,
        transcript: Transcript,
        audio: Path,
    ) -> None:
        stt = _FakeSTT(transcript)
        llm = _FakeLLM(LLMError("ollama is down"))
        with pytest.raises(LLMError, match="down"):
            run_pipeline(audio_path=audio, settings=settings, stt_engine=stt, llm_client=llm)

    def test_extraction_error_propagates(
        self,
        settings: Settings,
        transcript: Transcript,
        audio: Path,
    ) -> None:
        # Two invalid responses (>7 bullets) → ExtractionError.
        bad = {"summary_bullets": [f"b{i}" for i in range(10)], "action_items": []}
        llm = _FakeLLM(bad)  # always returns the same bad payload
        stt = _FakeSTT(transcript)
        with pytest.raises(ExtractionError):
            run_pipeline(audio_path=audio, settings=settings, stt_engine=stt, llm_client=llm)


# ---------------------------------------------------------------------------
# default backends from settings
# ---------------------------------------------------------------------------


class TestDefaultBackends:
    def test_omitted_engines_are_built_from_settings(
        self,
        settings: Settings,
        transcript: Transcript,
        valid_notes_dict: dict[str, Any],
        audio: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When stt_engine / llm_client are None, the pipeline defers to the factories."""
        stt_calls: list[Settings] = []
        llm_calls: list[Settings] = []

        def fake_get_stt(s: Settings) -> _FakeSTT:
            stt_calls.append(s)
            return _FakeSTT(transcript)

        def fake_get_llm(s: Settings) -> _FakeLLM:
            llm_calls.append(s)
            return _FakeLLM(valid_notes_dict)

        # Patch the symbols the pipeline module captured at import.
        monkeypatch.setattr("meeting_copilot.pipeline.get_stt_engine", fake_get_stt)
        monkeypatch.setattr("meeting_copilot.pipeline.get_llm_client", fake_get_llm)

        run_pipeline(audio_path=audio, settings=settings)
        assert stt_calls == [settings]
        assert llm_calls == [settings]
