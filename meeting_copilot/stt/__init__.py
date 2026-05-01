"""Speech-to-text package.

Public surface:
- :class:`~meeting_copilot.stt.base.STTEngine` — the Protocol every STT backend implements.
- :class:`~meeting_copilot.stt.whisper.FasterWhisperEngine` — local faster-whisper backend.
- :func:`get_stt_engine` — settings-driven factory; preferred entry point for callers.
"""

from __future__ import annotations

from meeting_copilot.config import Settings
from meeting_copilot.stt.base import STTEngine
from meeting_copilot.stt.whisper import FasterWhisperEngine


def get_stt_engine(settings: Settings) -> STTEngine:
    """Return the STT engine configured by ``settings``.

    Phase 1 only ships :class:`FasterWhisperEngine`. Future backends
    (whisper.cpp, cloud STT) plug in here keyed off a future
    ``settings.stt_provider`` field.
    """
    return FasterWhisperEngine.from_settings(settings)


__all__ = ["FasterWhisperEngine", "STTEngine", "get_stt_engine"]
