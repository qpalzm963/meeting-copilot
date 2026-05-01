"""Tests for :mod:`meeting_copilot.cli`.

Driven through Typer's :class:`typer.testing.CliRunner` so we exercise the
real argument parser, exit codes, and stdout/stderr separation.

The pipeline is monkey-patched module-level so no STT/LLM is actually
invoked. Tests verify:

- CLI flags map to settings overrides (``--stt-model``, ``--llm-model``,
  ``--language``).
- ``--output`` writes Markdown to the chosen path.
- Default output is ``<audio basename>.md`` next to the audio.
- ``--no-transcript`` omits the transcript section.
- Each domain exception class maps to the documented exit code.
- Missing audio file fails at argument parsing (typer's own validation).
- ``--help`` works without invoking the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from meeting_copilot.cli import (
    EXIT_CONFIG,
    EXIT_EXTRACTION,
    EXIT_LLM,
    EXIT_NOT_IMPLEMENTED,
    EXIT_OK,
    EXIT_STT,
    app,
)
from meeting_copilot.errors import (
    ExtractionError,
    LLMError,
    ProviderNotImplementedError,
    STTError,
)
from meeting_copilot.formatters.markdown import HEADING_TRANSCRIPT
from meeting_copilot.models import ActionItem, MeetingNotes, Segment, Transcript

runner = CliRunner()
# In click 8.2+ / typer 0.13+, CliRunner separates stdout/stderr by default;
# we read ``result.stdout`` and ``result.stderr`` directly. Older versions
# would need ``CliRunner(mix_stderr=False)``.


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    p = tmp_path / "meeting.mp3"
    p.write_bytes(b"fake audio bytes")
    return p


@pytest.fixture
def transcript() -> Transcript:
    return Transcript(
        text="今天會議重點。",
        language="zh",
        duration_seconds=5.0,
        segments=[Segment(id=0, start=0.0, end=5.0, text="今天會議重點。")],
        audio_filename="meeting.mp3",
    )


@pytest.fixture
def notes() -> MeetingNotes:
    return MeetingNotes(
        summary_bullets=["重點一", "重點二"],
        action_items=[ActionItem(owner="小明", task="完成 API", due_date="TBD")],
        language="zh-Hant",
    )


@pytest.fixture
def stub_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    transcript: Transcript,
    notes: MeetingNotes,
) -> dict[str, Any]:
    """Patch ``run_pipeline`` to return canned models without doing real work.

    Returns a dict the test can inspect to see what kwargs were passed.
    """
    captured: dict[str, Any] = {}

    def fake_run_pipeline(**kwargs: Any) -> tuple[Transcript, MeetingNotes]:
        captured.update(kwargs)
        # Drive the progress callbacks so we exercise the same UI code path
        # the production pipeline would.
        on_seg = kwargs.get("on_stt_segment")
        if on_seg is not None:
            for seg in transcript.segments:
                on_seg(seg)
        on_start = kwargs.get("on_extraction_start")
        if on_start is not None:
            on_start()
        return transcript, notes

    monkeypatch.setattr("meeting_copilot.pipeline.run_pipeline", fake_run_pipeline)
    return captured


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------


class TestHappyPath:
    def test_writes_markdown_to_cwd_default(
        self,
        audio: Path,
        stub_pipeline: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Phase 3 review #4: default output is now CWD-relative, not
        # adjacent to the audio (which often sits in the gitignored
        # samples/ directory).
        cwd = tmp_path / "work"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        result = runner.invoke(app, ["run", str(audio)])
        assert result.exit_code == EXIT_OK, result.output

        # Phase 3 review #12: pin the exact filename rather than reusing
        # the production code's `with_suffix` (which would tautologically
        # always agree with the test).
        out_path = cwd / "meeting.md"
        assert out_path.exists()
        text = out_path.read_text(encoding="utf-8")
        assert "重點一" in text
        assert "## Action Items" in text

    def test_writes_markdown_to_custom_path(
        self,
        audio: Path,
        stub_pipeline: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "out" / "notes.md"
        result = runner.invoke(app, ["run", str(audio), "-o", str(out)])
        assert result.exit_code == EXIT_OK, result.output
        assert out.exists()
        # The CLI should create parent directories automatically.
        assert out.parent.is_dir()

    def test_no_transcript_flag_omits_transcript_section(
        self,
        audio: Path,
        stub_pipeline: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "notes.md"
        result = runner.invoke(app, ["run", str(audio), "-o", str(out), "--no-transcript"])
        assert result.exit_code == EXIT_OK, result.output
        text = out.read_text(encoding="utf-8")
        # Phase 3 review #11: assert against the exported constant rather
        # than a hardcoded heading string, so the test breaks if the
        # heading itself is renamed (the right thing to be loud about).
        assert HEADING_TRANSCRIPT not in text


# ---------------------------------------------------------------------------
# settings overrides
# ---------------------------------------------------------------------------


class TestSettingsOverrides:
    def test_stt_model_override_threads_into_settings(
        self,
        audio: Path,
        stub_pipeline: dict[str, Any],
    ) -> None:
        result = runner.invoke(app, ["run", str(audio), "--stt-model", "medium"])
        assert result.exit_code == EXIT_OK, result.output
        assert stub_pipeline["settings"].stt_model == "medium"

    def test_llm_model_override_threads_into_settings(
        self,
        audio: Path,
        stub_pipeline: dict[str, Any],
    ) -> None:
        result = runner.invoke(app, ["run", str(audio), "--llm-model", "qwen2.5:7b-instruct"])
        assert result.exit_code == EXIT_OK, result.output
        assert stub_pipeline["settings"].ollama_model == "qwen2.5:7b-instruct"

    def test_language_override_threads_into_settings(
        self,
        audio: Path,
        stub_pipeline: dict[str, Any],
    ) -> None:
        result = runner.invoke(app, ["run", str(audio), "--language", "en"])
        assert result.exit_code == EXIT_OK, result.output
        assert stub_pipeline["settings"].language == "en"


# ---------------------------------------------------------------------------
# exit codes
# ---------------------------------------------------------------------------


class TestExitCodes:
    @pytest.mark.parametrize(
        ("exception", "expected_code"),
        [
            (STTError("corrupt audio"), EXIT_STT),
            (LLMError("ollama down"), EXIT_LLM),
            (
                ExtractionError("schema fail"),
                EXIT_EXTRACTION,
            ),
            (ProviderNotImplementedError("anthropic later"), EXIT_NOT_IMPLEMENTED),
        ],
    )
    def test_pipeline_exception_maps_to_exit_code(
        self,
        audio: Path,
        monkeypatch: pytest.MonkeyPatch,
        exception: Exception,
        expected_code: int,
    ) -> None:
        def boom(**_: Any) -> None:
            raise exception

        monkeypatch.setattr("meeting_copilot.pipeline.run_pipeline", boom)
        result = runner.invoke(app, ["run", str(audio)])
        assert result.exit_code == expected_code

    def test_bad_env_var_maps_to_exit_config(
        self,
        audio: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Phase 3 review #2 + #6: malformed env var produces EXIT_CONFIG, not a stack trace."""
        # An unknown LLM provider trips the Literal validator in Settings,
        # which `get_settings` translates to ConfigError.
        monkeypatch.setenv("LLM_PROVIDER", "huggingface")
        # The autouse clear_settings_cache fixture takes care of cleanup.
        result = runner.invoke(app, ["run", str(audio)])
        assert result.exit_code == EXIT_CONFIG, result.output
        # The error must mention "configuration" so the user knows where to look.
        assert "configuration" in result.output.lower() or "config" in result.output.lower()


# ---------------------------------------------------------------------------
# stream routing
# ---------------------------------------------------------------------------


class TestStreamRouting:
    """Phase 3 review #15 — success goes to stdout, errors to stderr."""

    def test_error_message_lands_in_stderr(
        self,
        audio: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def boom(**_: Any) -> None:
            raise STTError("corrupt audio file")

        monkeypatch.setattr("meeting_copilot.pipeline.run_pipeline", boom)
        result = runner.invoke(app, ["run", str(audio)])
        assert result.exit_code == EXIT_STT
        assert "corrupt audio file" in result.stderr
        # Don't echo the raw error message into stdout where a shell
        # pipeline grepping for success markers would be confused.
        assert "corrupt audio file" not in result.stdout

    def test_success_summary_lands_in_stdout(
        self,
        audio: Path,
        stub_pipeline: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        cwd = tmp_path / "work"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        result = runner.invoke(app, ["run", str(audio)])
        assert result.exit_code == EXIT_OK
        # The "✔ Wrote ..." line is success output → stdout.
        assert "Wrote" in result.stdout


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------


class TestArgParsing:
    def test_help_shows_run_command(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == EXIT_OK
        assert "run" in result.output

    def test_run_help_lists_options(self) -> None:
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == EXIT_OK
        assert "--stt-model" in result.output
        assert "--llm-model" in result.output
        assert "--no-transcript" in result.output

    def test_missing_audio_file_fails_arg_validation(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["run", str(tmp_path / "does-not-exist.mp3")])
        # Typer's own validation rejects non-existent files at parse time.
        assert result.exit_code != EXIT_OK
