"""End-to-end pipeline orchestration: audio file → transcript → meeting notes.

This is the single entry point shared by the CLI (Phase 3), the future
FastAPI receiver (Phase 4), and the future Slack/Teams bot (Phase 6).
Keeping the orchestration here means each frontend only deals with its
own concerns (HTTP plumbing, terminal UI) and stays thin.

Design choices
--------------

- **Dependency-injected backends.** ``stt_engine`` and ``llm_client`` are
  optional: when ``None``, we build them from ``settings``. Tests pass
  fakes; production passes ``None``.
- **No I/O for output.** This function does *not* write the Markdown to
  disk — that's the CLI's job. We return the in-memory models so the
  caller can format / persist / forward as it sees fit.
- **Streaming progress hooks.** Two optional callbacks (``on_stt_segment``
  and ``on_extraction_start``) let the CLI drive a ``rich.progress`` bar
  without coupling the pipeline to any specific UI library.
- **Errors propagate.** ``STTError``, ``LLMError``, and ``ExtractionError``
  bubble up unchanged; the CLI maps them to exit codes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from meeting_copilot.config import Settings
from meeting_copilot.extractor import extract_meeting_notes
from meeting_copilot.llm import get_llm_client
from meeting_copilot.llm.base import LLMClient
from meeting_copilot.models import MeetingNotes, Segment, Transcript
from meeting_copilot.stt import get_stt_engine
from meeting_copilot.stt.base import STTEngine

logger = logging.getLogger(__name__)


_UNSET = object()


def run_pipeline(
    audio_path: Path,
    *,
    settings: Settings,
    language: str | None | object = _UNSET,
    stt_engine: STTEngine | None = None,
    llm_client: LLMClient | None = None,
    on_stt_segment: Callable[[Segment], None] | None = None,
    on_extraction_start: Callable[[], None] | None = None,
) -> tuple[Transcript, MeetingNotes]:
    """Run the full STT → extractor pipeline on ``audio_path``.

    :param audio_path: Path to the meeting audio file. Format compatibility
        is the STT backend's responsibility.
    :param settings: Runtime settings — used to build default backends
        when ``stt_engine`` / ``llm_client`` are ``None``.
    :param language: ISO 639-1 language hint to pass to STT. Defaults to
        ``settings.language`` (or ``None`` if the setting is empty). Pass
        an explicit ``str`` to override per request — Phase 4 / Phase 6
        will take this from per-call HTTP/Slack inputs without rebuilding
        Settings.
    :param stt_engine: Override the default STT engine. ``None`` builds
        one from ``settings``.
    :param llm_client: Override the default LLM client. ``None`` builds
        one from ``settings``.
    :param on_stt_segment: Optional callback fired once per decoded STT
        segment. Used by the CLI for live progress.
    :param on_extraction_start: Optional callback fired once after STT
        finishes and before the LLM call begins. The CLI uses it to
        switch its progress UI from "transcribing" to "extracting".
    :returns: ``(transcript, notes)``. Both are validated and immutable.

    :raises ~meeting_copilot.errors.STTError: from the STT layer.
    :raises ~meeting_copilot.errors.LLMError: from the LLM client.
    :raises ~meeting_copilot.errors.ExtractionError: from the extractor.
    """
    stt = stt_engine if stt_engine is not None else get_stt_engine(settings)
    llm = llm_client if llm_client is not None else get_llm_client(settings)

    if language is _UNSET:
        language_hint: str | None = settings.language or None
    else:
        # Caller passed an explicit value (possibly None to disable the hint).
        language_hint = language  # type: ignore[assignment]

    logger.info("Pipeline starting on %s (language=%s)", audio_path, language_hint or "auto")

    transcript = stt.transcribe(
        audio_path,
        language=language_hint,
        on_segment=on_stt_segment,
    )

    if on_extraction_start is not None:
        on_extraction_start()

    notes = extract_meeting_notes(transcript, llm)

    logger.info(
        "Pipeline complete: %d segments transcribed, %d action items extracted",
        len(transcript.segments),
        len(notes.action_items),
    )
    return transcript, notes
