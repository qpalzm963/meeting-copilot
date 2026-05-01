"""Tests for the STT layer.

Layered to mirror the production code:

- :class:`TestSTTEngineProtocol` — structural conformance: a fake with the
  expected ``transcribe`` signature should be usable wherever an
  :class:`STTEngine` is expected (verified by mypy at type-check time;
  here we exercise the ducktyped contract by *calling* both fake and real
  engines through the same code path).

- :class:`TestFasterWhisperEngineConstruction` — construction-time
  invariants (no model load, ``from_settings`` plumbs every field).

- :class:`TestFasterWhisperEngineErrors` — error wrapping behaviour.

- :class:`TestFasterWhisperEngineHappyPath` — end-to-end call against an
  injected fake ``WhisperModel`` (proves the lazy-load + transcribe wiring).

- :class:`TestFasterWhisperEngineLazyLoad` — verifies the threadsafe
  double-checked-locking lazy load.

- :class:`TestFactory` — settings-driven factory.

- :class:`TestFasterWhisperIntegration` — gated by ``@pytest.mark.integration``;
  loads a real (small) model and transcribes a synthesised audio sample.
  Run with ``uv run pytest -m integration`` (skipped by default).
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from meeting_copilot.config import Settings
from meeting_copilot.errors import STTError
from meeting_copilot.models import Segment, Transcript
from meeting_copilot.stt import get_stt_engine
from meeting_copilot.stt.base import STTEngine
from meeting_copilot.stt.whisper import FasterWhisperEngine

# --- helpers / fakes ---------------------------------------------------------


class _RawSegment:
    """Stand-in for ``faster_whisper.transcribe.Segment`` (only the fields we read)."""

    def __init__(self, id_: int, start: float, end: float, text: str) -> None:
        self.id = id_
        self.start = start
        self.end = end
        self.text = text


class _Info:
    """Stand-in for ``faster_whisper.transcribe.TranscriptionInfo``."""

    def __init__(
        self,
        language: str = "zh",
        duration: float = 12.34,
        language_probability: float | None = 0.97,
    ) -> None:
        self.language = language
        self.duration = duration
        self.language_probability = language_probability


class _RecordingFakeWhisperModel:
    """Captures kwargs passed to ``transcribe`` so we can assert on flow-through."""

    def __init__(
        self,
        segments: list[_RawSegment] | None = None,
        info: _Info | None = None,
    ) -> None:
        self._segments = segments or [_RawSegment(0, 0.0, 1.0, "你好")]
        self._info = info or _Info()
        self.last_kwargs: dict[str, Any] = {}
        self.call_count = 0

    def transcribe(self, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        self.last_kwargs = kwargs
        return iter(self._segments), self._info


# --- Protocol contract -------------------------------------------------------


class _FakeEngine:
    """Reference fake used to exercise STTEngine consumers in tests."""

    def __init__(self, response: Transcript) -> None:
        self._response = response
        self.calls: list[tuple[Path, str | None]] = []

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        on_segment: Any = None,
    ) -> Transcript:
        self.calls.append((audio_path, language))
        if on_segment is not None:
            for s in self._response.segments:
                on_segment(s)
        return self._response


def _drive(engine: STTEngine, path: Path) -> Transcript:
    """Helper that calls into the Protocol; used to confirm ducktyping works."""
    return engine.transcribe(path, language="en")


class TestSTTEngineProtocol:
    def test_fake_drives_via_protocol(self) -> None:
        canned = Transcript(text="hi", language="en", duration_seconds=1.0)
        fake = _FakeEngine(canned)
        result = _drive(fake, Path("/tmp/x.mp3"))
        assert result is canned
        assert fake.calls == [(Path("/tmp/x.mp3"), "en")]

    def test_real_engine_drives_via_protocol(self, tmp_path: Path) -> None:
        engine = FasterWhisperEngine()
        engine._model = _RecordingFakeWhisperModel()  # type: ignore[assignment]
        audio = tmp_path / "x.mp3"
        audio.write_bytes(b"fake")
        result = _drive(engine, audio)
        assert isinstance(result, Transcript)


# --- FasterWhisperEngine unit tests ------------------------------------------


class TestFasterWhisperEngineConstruction:
    def test_default_construction_does_not_load_model(self) -> None:
        engine = FasterWhisperEngine()
        assert engine._model is None

    def test_from_settings_threads_every_field(self) -> None:
        settings = Settings(
            stt_model="medium",
            stt_compute_type="int8",
            stt_device="cpu",
            stt_beam_size=1,
            stt_vad_filter=False,
        )
        engine = FasterWhisperEngine.from_settings(settings)
        assert engine.model_name == "medium"
        assert engine._compute_type == "int8"
        assert engine._device == "cpu"
        assert engine._beam_size == 1
        assert engine._vad_filter is False

    def test_model_name_property_exposed(self) -> None:
        engine = FasterWhisperEngine(model_name="custom")
        assert engine.model_name == "custom"


class TestFasterWhisperEngineErrors:
    def test_missing_audio_file_raises_stt_error(self, tmp_path: Path) -> None:
        engine = FasterWhisperEngine()
        with pytest.raises(STTError, match="not found"):
            engine.transcribe(tmp_path / "does-not-exist.mp3")

    def test_directory_path_raises_stt_error(self, tmp_path: Path) -> None:
        engine = FasterWhisperEngine()
        with pytest.raises(STTError, match="not a file"):
            engine.transcribe(tmp_path)

    def test_underlying_engine_failure_wrapped(self, tmp_path: Path) -> None:
        audio = tmp_path / "fake.mp3"
        audio.write_bytes(b"not really an mp3")

        class BoomModel:
            def transcribe(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("decoder exploded")

        engine = FasterWhisperEngine()
        engine._model = BoomModel()  # type: ignore[assignment]

        with pytest.raises(STTError, match="decoder exploded") as exc_info:
            engine.transcribe(audio)
        # Cause should be preserved for diagnostics.
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    def test_invalid_segment_from_engine_raises_stt_error(self, tmp_path: Path) -> None:
        """If the engine emits ``end < start`` we surface STTError, not ValidationError."""
        audio = tmp_path / "fake.mp3"
        audio.write_bytes(b"x")

        bad_segment = _RawSegment(id_=0, start=5.0, end=2.0, text="bad")
        model = _RecordingFakeWhisperModel(segments=[bad_segment])
        engine = FasterWhisperEngine()
        engine._model = model  # type: ignore[assignment]

        with pytest.raises(STTError, match="invalid transcript"):
            engine.transcribe(audio)


class TestFasterWhisperEngineHappyPath:
    """Drive the real ``transcribe`` method against an injected fake model."""

    def _audio(self, tmp_path: Path) -> Path:
        audio = tmp_path / "fake.mp3"
        audio.write_bytes(b"placeholder bytes")
        return audio

    def test_returns_validated_transcript(self, tmp_path: Path) -> None:
        audio = self._audio(tmp_path)
        model = _RecordingFakeWhisperModel(
            segments=[
                _RawSegment(0, 0.0, 4.5, "今天會議重點。"),
                _RawSegment(1, 4.5, 12.34, "下週要交付。"),
            ],
            info=_Info(language="zh", duration=12.34, language_probability=0.99),
        )
        engine = FasterWhisperEngine(model_name="large-v3-turbo")
        engine._model = model  # type: ignore[assignment]

        transcript = engine.transcribe(audio, language="zh")

        assert isinstance(transcript, Transcript)
        assert transcript.language == "zh"
        assert transcript.duration_seconds == pytest.approx(12.34)
        assert transcript.model_name == "large-v3-turbo"
        assert transcript.audio_filename == "fake.mp3"
        assert transcript.language_probability == pytest.approx(0.99)
        assert len(transcript.segments) == 2
        assert transcript.text == "今天會議重點。下週要交付。"
        assert all(isinstance(s, Segment) for s in transcript.segments)

    def test_english_segments_concat_with_correct_spacing(self, tmp_path: Path) -> None:
        """Whisper's English segments include leading spaces; concat preserves them."""
        audio = self._audio(tmp_path)
        model = _RecordingFakeWhisperModel(
            segments=[
                _RawSegment(0, 0.0, 1.0, " hello"),
                _RawSegment(1, 1.0, 2.0, " world"),
                _RawSegment(2, 2.0, 3.0, "!"),
            ],
            info=_Info(language="en", duration=3.0, language_probability=0.95),
        )
        engine = FasterWhisperEngine()
        engine._model = model  # type: ignore[assignment]

        transcript = engine.transcribe(audio, language="en")
        assert transcript.text == "hello world!"

    def test_kwargs_flow_through_to_underlying_model(self, tmp_path: Path) -> None:
        """Engine config (beam_size, vad_filter, language) reaches WhisperModel.transcribe."""
        audio = self._audio(tmp_path)
        model = _RecordingFakeWhisperModel()
        engine = FasterWhisperEngine(beam_size=1, vad_filter=False)
        engine._model = model  # type: ignore[assignment]

        engine.transcribe(audio, language="ZH")  # uppercase to test normalisation

        assert model.last_kwargs["beam_size"] == 1
        assert model.last_kwargs["vad_filter"] is False
        # Language hint was upper-cased by caller — engine should lowercase it.
        assert model.last_kwargs["language"] == "zh"

    def test_no_language_hint_passes_none_through(self, tmp_path: Path) -> None:
        audio = self._audio(tmp_path)
        model = _RecordingFakeWhisperModel()
        engine = FasterWhisperEngine()
        engine._model = model  # type: ignore[assignment]

        engine.transcribe(audio)
        assert model.last_kwargs["language"] is None

    def test_on_segment_callback_fires_per_segment(self, tmp_path: Path) -> None:
        audio = self._audio(tmp_path)
        model = _RecordingFakeWhisperModel(
            segments=[
                _RawSegment(0, 0.0, 1.0, "a"),
                _RawSegment(1, 1.0, 2.0, "b"),
                _RawSegment(2, 2.0, 3.0, "c"),
            ],
        )
        engine = FasterWhisperEngine()
        engine._model = model  # type: ignore[assignment]

        seen: list[Segment] = []
        engine.transcribe(audio, on_segment=seen.append)

        assert len(seen) == 3
        assert all(isinstance(s, Segment) for s in seen)
        assert [s.id for s in seen] == [0, 1, 2]

    def test_language_probability_none_is_preserved(self, tmp_path: Path) -> None:
        audio = self._audio(tmp_path)
        model = _RecordingFakeWhisperModel(info=_Info(language_probability=None))
        engine = FasterWhisperEngine()
        engine._model = model  # type: ignore[assignment]

        transcript = engine.transcribe(audio)
        assert transcript.language_probability is None


class TestFasterWhisperEngineLazyLoad:
    """The lazy-load contract: model is built exactly once even under threads."""

    def test_loads_model_on_first_transcribe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        audio = tmp_path / "x.mp3"
        audio.write_bytes(b"x")

        construct_calls: list[dict[str, Any]] = []

        def _factory(*args: Any, **kwargs: Any) -> _RecordingFakeWhisperModel:
            construct_calls.append({"args": args, "kwargs": kwargs})
            return _RecordingFakeWhisperModel()

        monkeypatch.setattr("faster_whisper.WhisperModel", _factory, raising=True)

        engine = FasterWhisperEngine(
            model_name="medium", compute_type="int8", device="cpu"
        )

        engine.transcribe(audio)
        engine.transcribe(audio)
        engine.transcribe(audio)

        # Model constructed exactly once; subsequent calls reuse it.
        assert len(construct_calls) == 1
        args = construct_calls[0]["args"]
        assert args[0] == "medium"
        assert construct_calls[0]["kwargs"] == {
            "device": "cpu",
            "compute_type": "int8",
        }

    def test_concurrent_first_calls_do_not_double_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two threads racing the first transcribe must construct the model once."""
        audio = tmp_path / "x.mp3"
        audio.write_bytes(b"x")

        construct_count = 0
        construct_count_lock = threading.Lock()

        def _slow_factory(*args: Any, **kwargs: Any) -> _RecordingFakeWhisperModel:
            nonlocal construct_count
            time.sleep(0.05)
            with construct_count_lock:
                construct_count += 1
            return _RecordingFakeWhisperModel()

        monkeypatch.setattr("faster_whisper.WhisperModel", _slow_factory, raising=True)

        engine = FasterWhisperEngine()

        results: list[Transcript | Exception] = []

        def _run() -> None:
            try:
                results.append(engine.transcribe(audio))
            except Exception as e:
                results.append(e)

        threads = [threading.Thread(target=_run) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert construct_count == 1, "WhisperModel must be constructed exactly once"
        assert all(isinstance(r, Transcript) for r in results)
        assert len(results) == 4


# --- Factory ----------------------------------------------------------------


class TestFactory:
    def test_get_stt_engine_returns_faster_whisper(self) -> None:
        engine = get_stt_engine(Settings())
        assert isinstance(engine, FasterWhisperEngine)


# --- Integration ------------------------------------------------------------


@pytest.mark.integration
class TestFasterWhisperIntegration:
    """Real end-to-end test: TTS a sample with macOS ``say``, transcribe, assert.

    Skipped by default; run with::

        uv run pytest -m integration

    Requires:
    - macOS with the ``say`` command
    - ffmpeg on PATH
    - First run downloads ~500 MB of ``medium`` Whisper weights to ~/.cache/huggingface/.
    """

    @pytest.fixture
    def synth_audio(self, tmp_path: Path) -> Path:
        if shutil.which("say") is None or shutil.which("ffmpeg") is None:
            pytest.skip("requires macOS `say` and `ffmpeg`")

        aiff = tmp_path / "synth.aiff"
        mp3 = tmp_path / "synth.mp3"
        subprocess.run(
            [
                "say",
                "-v",
                "Mei-Jia",
                "-o",
                str(aiff),
                "今天會議重點。請小明下週前完成登入 API。",
            ],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), str(mp3)],
            check=True,
        )
        return mp3

    def test_transcribes_synthetic_chinese_audio(self, synth_audio: Path) -> None:
        # ``medium`` is the lightest model with passable Mandarin quality;
        # large-v3-turbo would be more representative of production but
        # 1.6 GB download is unfriendly for first-time CI runs.
        engine = FasterWhisperEngine(model_name="medium", compute_type="int8")
        transcript = engine.transcribe(synth_audio, language="zh")

        assert transcript.language == "zh"
        assert transcript.duration_seconds > 1.0
        assert len(transcript.segments) >= 1
        # Tighten over the previous "any one of three keywords" check:
        # a degraded transcription should fail visibly, not silently pass.
        keywords = ["小明", "API", "會議", "下週", "登入"]
        hits = sum(1 for kw in keywords if kw in transcript.text)
        assert hits >= 2, (
            f"expected ≥2 keywords in transcript, got {hits}: {transcript.text!r}"
        )
        assert len(transcript.text) >= 10
