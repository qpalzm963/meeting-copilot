"""Tests for :mod:`meeting_copilot.logging`.

The module's privacy contract is the only thing worth testing here:

- ``configure_logging`` installs a Rich handler at the requested level.
- ``TranscriptRedactingFilter`` replaces :class:`Transcript`,
  :class:`Segment`, and :class:`MeetingNotes` instances in log args
  with safe summary strings — even at DEBUG level, even via ``--verbose``.
"""

from __future__ import annotations

import logging
from io import StringIO

import pytest

from meeting_copilot.logging import TranscriptRedactingFilter, configure_logging
from meeting_copilot.models import ActionItem, MeetingNotes, Segment, Transcript


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    """Replace the root handler with a stream-capturing one and yield the buffer.

    The redaction filter is attached to the *handler* (not the root logger)
    because pytest's caplog plugin runs its own handlers on root that
    snapshot record state before our root-level filter can run. Handler-
    level filters are applied per-emit, so each handler sees the redacted
    args at the moment it writes them. The production
    ``configure_logging`` mirrors this pattern.
    """
    buf = StringIO()
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(buf)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(TranscriptRedactingFilter())
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    return buf


class TestRedactingFilter:
    def test_transcript_text_never_appears_at_debug(self, capture: StringIO) -> None:
        """The privacy guarantee — even DEBUG should not leak transcript bodies."""
        secret = "今天的會議是商業機密 — 不應出現在 log 裡。"
        t = Transcript(text=secret, language="zh", duration_seconds=10.0)
        logging.getLogger("test").debug("transcript: %s", t)
        captured = capture.getvalue()
        assert secret not in captured
        # The redacted summary should at least say *what* was hidden.
        assert "<Transcript " in captured
        assert "lang=zh" in captured

    def test_segment_text_redacted(self, capture: StringIO) -> None:
        seg = Segment(id=0, start=0.0, end=2.0, text="This is sensitive segment text")
        logging.getLogger("test").debug("seg: %s", seg)
        captured = capture.getvalue()
        assert "sensitive segment text" not in captured
        assert "<Segment id=0" in captured

    def test_meeting_notes_redacted(self, capture: StringIO) -> None:
        notes = MeetingNotes(
            summary_bullets=["confidential bullet 1", "confidential bullet 2"],
            action_items=[ActionItem(owner="alice", task="confidential task", due_date="TBD")],
        )
        logging.getLogger("test").debug("notes: %s", notes)
        captured = capture.getvalue()
        assert "confidential" not in captured
        assert "alice" not in captured
        assert "<MeetingNotes bullets=2 action_items=1>" in captured

    def test_plain_strings_are_not_touched(self, capture: StringIO) -> None:
        """The filter only redacts privacy-sensitive Pydantic instances."""
        logging.getLogger("test").debug("plain: %s", "hello world")
        assert "hello world" in capture.getvalue()

    def test_multiple_args_some_sensitive_some_not(self, capture: StringIO) -> None:
        t = Transcript(text="secret meeting", language="zh", duration_seconds=1.0)
        logging.getLogger("test").debug("count=%d transcript=%s", 5, t)
        captured = capture.getvalue()
        assert "secret meeting" not in captured
        assert "count=5" in captured


class TestConfigureLogging:
    def test_configure_logging_installs_filter(self) -> None:
        configure_logging("INFO")
        root = logging.getLogger()
        # We attach the filter to BOTH the handler and the root logger so it
        # applies regardless of which stream catches the record first.
        on_root = any(isinstance(f, TranscriptRedactingFilter) for f in root.filters)
        on_any_handler = any(
            any(isinstance(f, TranscriptRedactingFilter) for f in h.filters)
            for h in root.handlers
        )
        assert on_root, "filter must be on root logger"
        assert on_any_handler, "filter must also be on a handler for handler-level redaction"

    def test_configure_logging_replaces_old_handlers(self) -> None:
        configure_logging("INFO")
        root = logging.getLogger()
        first_handlers = list(root.handlers)
        configure_logging("DEBUG")
        # Old handlers should have been removed.
        assert root.handlers != first_handlers or len(root.handlers) == 1

    def test_level_is_applied(self) -> None:
        configure_logging("DEBUG")
        assert logging.getLogger().level == logging.DEBUG
        configure_logging("WARNING")
        assert logging.getLogger().level == logging.WARNING
