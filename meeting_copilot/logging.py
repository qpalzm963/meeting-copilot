"""Logging setup — stdlib :mod:`logging` with a Rich handler for colourised output.

Modules call :func:`configure_logging` once (typically from the CLI / API entry
point) and then use ``logging.getLogger(__name__)`` as usual.

Privacy guarantee
-----------------
Whisper transcripts and ``MeetingNotes`` may contain meeting content the user
considers private. We protect that content at *two* layers:

1. **Authorial discipline**: production modules log lengths / segment counts
   ("transcript=42ch, language=zh"), never the raw text.
2. **Defensive filter**: :class:`TranscriptRedactingFilter` is installed on
   the root logger and redacts any log record whose ``args`` includes a
   :class:`Transcript`, :class:`Segment`, or :class:`MeetingNotes` instance.
   This catches the case where a future contributor accidentally writes
   ``logger.debug("transcript: %s", transcript)`` while debugging — under
   ``--verbose``, that would otherwise spill the audio's content into a
   terminal the user might paste publicly.

The filter is intentionally narrow (only redacts ``args`` that are *Pydantic
instances* of the privacy-sensitive models). Plain strings flowing through
``%s`` are untouched — the user controls what they format.
"""

from __future__ import annotations

import logging

from rich.logging import RichHandler

from meeting_copilot.models import MeetingNotes, Segment, Transcript


class TranscriptRedactingFilter(logging.Filter):
    """Replace privacy-sensitive Pydantic instances in log args with safe summaries."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            args = record.args if isinstance(record.args, tuple) else (record.args,)
            record.args = tuple(self._redact(a) for a in args)
        return True

    @staticmethod
    def _redact(value: object) -> object:
        if isinstance(value, Transcript):
            return (
                f"<Transcript len={len(value.text)} "
                f"lang={value.language} segs={len(value.segments)}>"
            )
        if isinstance(value, Segment):
            return f"<Segment id={value.id} {value.start:.2f}-{value.end:.2f}s>"
        if isinstance(value, MeetingNotes):
            return (
                f"<MeetingNotes bullets={len(value.summary_bullets)} "
                f"action_items={len(value.action_items)}>"
            )
        return value


def configure_logging(level: str = "INFO") -> None:
    """Install a Rich-formatted handler on the root logger.

    Idempotent: calling more than once will replace existing handlers with
    a fresh Rich handler at the given level. Always installs the
    :class:`TranscriptRedactingFilter` defensively.

    :param level: Root log level, e.g. ``"INFO"`` or ``"DEBUG"``.
    """
    root = logging.getLogger()
    # Wipe existing handlers so re-configuration takes effect (e.g. in tests).
    for h in list(root.handlers):
        root.removeHandler(h)
    for f in list(root.filters):
        root.removeFilter(f)

    handler = RichHandler(
        rich_tracebacks=True,
        show_time=True,
        show_path=False,
        markup=False,
    )
    handler.setFormatter(logging.Formatter(fmt="%(message)s", datefmt="[%X]"))

    # Install the redaction filter on BOTH the handler and the root logger.
    # Handler-level filters are applied per-emit (the safe redaction reaches
    # whatever stream this handler writes to). Root-level coverage catches
    # third-party handlers we didn't add.
    redactor = TranscriptRedactingFilter()
    handler.addFilter(redactor)
    root.addFilter(redactor)
    root.addHandler(handler)
    root.setLevel(level.upper())
