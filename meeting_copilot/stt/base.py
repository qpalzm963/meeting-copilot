"""STT backend Protocol.

The pipeline depends on this Protocol, *not* on any concrete implementation,
so we can swap backends (faster-whisper, whisper.cpp, cloud STT, a fake
in tests) without touching the orchestration layer.

A backend MUST:

1. Be constructible with no required arguments beyond what its own
   ``from_settings(settings)`` classmethod can supply. Callers should
   prefer :func:`meeting_copilot.stt.get_stt_engine` over instantiating
   concrete classes directly.
2. Wrap its native errors in :class:`~meeting_copilot.errors.STTError`
   so the CLI / API can produce a uniform exit code / response.
3. Return a fully-validated :class:`~meeting_copilot.models.Transcript`.
   Callers should never have to validate the return value again.

We deliberately do **not** mark this Protocol ``runtime_checkable``: the
runtime check only verifies attribute names exist, not signatures, which
gives a false sense of safety. Static type-checking via ``mypy`` is the
intended verification path; tests use the structural relationship instead
of ``isinstance``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from meeting_copilot.models import Segment, Transcript

SegmentCallback = Callable[[Segment], None]
"""Signature for the optional per-segment progress callback.

Backends that support streaming (faster-whisper does) call this for every
segment as it decodes. Callers compute progress as
``segment.end / total_seconds``. Backends that can't stream simply never
call it; the contract permits a backend to call it 0 or N times.
"""


class STTEngine(Protocol):
    """Transcribe an audio file to a :class:`Transcript`."""

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        on_segment: SegmentCallback | None = None,
    ) -> Transcript:
        """Transcribe ``audio_path`` and return a :class:`Transcript`.

        :param audio_path: Path to the audio file. Format support depends
            on the backend, but ``.mp3 / .wav / .m4a / .flac / .ogg / .webm``
            are expected to work for any production backend (faster-whisper
            handles them all via PyAV).
        :param language: ISO 639-1 hint, case-insensitive. ``None`` lets the
            engine auto-detect.
        :param on_segment: Optional callback invoked once per decoded
            segment. See :data:`SegmentCallback`. Used by the CLI for
            ``rich.progress`` updates.
        :raises ~meeting_copilot.errors.STTError: on unreadable file,
            unsupported format, or any underlying engine failure.
        """
        ...
