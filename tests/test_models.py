"""Tests for :mod:`meeting_copilot.models`.

We pin the wire format of :class:`Segment` and :class:`Transcript` here:

- field-level validation (``ge=0``, language normalisation)
- model-level invariants (segment time window, monotonic ordering)
- immutability (``frozen=True``)
- JSON round-trip fidelity (so we can serialise transcripts to disk)
- forward-compat: optional fields default sensibly; deserialisation of
  payloads missing the new fields still succeeds
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from meeting_copilot.models import Segment, Transcript


class TestSegment:
    def test_valid_segment(self) -> None:
        s = Segment(id=0, start=0.0, end=2.5, text="hello")
        assert s.id == 0
        assert s.text == "hello"

    def test_zero_length_segment_is_allowed(self) -> None:
        # VAD-trimmed segments may have start == end; allowed.
        Segment(id=1, start=3.0, end=3.0, text="")

    def test_end_before_start_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"end .* must be >= start"):
            Segment(id=1, start=5.0, end=2.0, text="bad")

    def test_negative_start_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Segment(id=0, start=-0.1, end=2.0, text="oops")

    def test_negative_id_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Segment(id=-1, start=0.0, end=1.0, text="x")

    def test_segment_is_frozen(self) -> None:
        s = Segment(id=0, start=0.0, end=1.0, text="x")
        with pytest.raises(ValidationError):
            s.text = "y"  # type: ignore[misc]

    def test_segment_is_hashable(self) -> None:
        # Frozen models are hashable, useful for de-duplication later.
        a = Segment(id=0, start=0.0, end=1.0, text="x")
        b = Segment(id=0, start=0.0, end=1.0, text="x")
        assert {a, b} == {a}

    def test_unicode_text_supported(self) -> None:
        # Whisper occasionally emits emoji / wide chars in hallucinations.
        s = Segment(id=0, start=0.0, end=1.0, text="你好👋 hello")
        assert s.text == "你好👋 hello"


class TestTranscript:
    def _seg(self, id_: int, start: float, end: float, text: str = "x") -> Segment:
        return Segment(id=id_, start=start, end=end, text=text)

    def test_minimal_valid_transcript(self) -> None:
        t = Transcript(text="hi", language="en", duration_seconds=1.5)
        assert t.text == "hi"
        assert t.language == "en"
        assert t.segments == []
        assert t.model_name is None
        assert t.audio_filename is None
        assert t.language_probability is None

    def test_default_created_at_is_utc_now(self) -> None:
        before = datetime.now(UTC)
        t = Transcript(text="x", language="en", duration_seconds=1.0)
        after = datetime.now(UTC)
        assert before <= t.created_at <= after
        assert t.created_at.tzinfo is UTC

    def test_language_is_lowercased(self) -> None:
        t = Transcript(text="x", language="ZH", duration_seconds=1.0)
        assert t.language == "zh"

    def test_language_is_stripped(self) -> None:
        t = Transcript(text="x", language="  zh  ", duration_seconds=1.0)
        assert t.language == "zh"

    def test_negative_duration_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Transcript(text="", language="en", duration_seconds=-1.0)

    def test_language_probability_must_be_in_unit_interval(self) -> None:
        Transcript(
            text="x", language="en", duration_seconds=1.0, language_probability=0.0
        )
        Transcript(
            text="x", language="en", duration_seconds=1.0, language_probability=1.0
        )
        with pytest.raises(ValidationError):
            Transcript(
                text="x", language="en", duration_seconds=1.0, language_probability=1.5
            )
        with pytest.raises(ValidationError):
            Transcript(
                text="x", language="en", duration_seconds=1.0, language_probability=-0.1
            )

    def test_segments_in_chronological_order(self) -> None:
        t = Transcript(
            text="a b",
            language="en",
            duration_seconds=10.0,
            segments=[
                self._seg(0, 0.0, 1.0, "a"),
                self._seg(1, 1.0, 2.0, " b"),
            ],
        )
        assert len(t.segments) == 2

    def test_out_of_order_segments_rejected(self) -> None:
        with pytest.raises(ValidationError, match="chronological order"):
            Transcript(
                text="x",
                language="en",
                duration_seconds=10.0,
                segments=[
                    self._seg(0, 5.0, 6.0),
                    self._seg(1, 1.0, 2.0),  # earlier than predecessor
                ],
            )

    def test_overlapping_starts_allowed(self) -> None:
        # Two segments starting at the same exact time is allowed (rare but
        # observed) — the validator only rejects *decreasing* starts.
        Transcript(
            text="x",
            language="en",
            duration_seconds=10.0,
            segments=[
                self._seg(0, 1.0, 2.0),
                self._seg(1, 1.0, 3.0),
            ],
        )

    def test_single_segment_is_valid(self) -> None:
        t = Transcript(
            text="hello",
            language="en",
            duration_seconds=2.0,
            segments=[self._seg(0, 0.0, 2.0, " hello")],
        )
        assert len(t.segments) == 1

    def test_empty_text_with_segments_is_permitted(self) -> None:
        # Phase 2 may decide to reject this in the extractor; the schema
        # itself doesn't enforce coherence between text and segments.
        Transcript(
            text="",
            language="en",
            duration_seconds=1.0,
            segments=[self._seg(0, 0.0, 1.0, "x")],
        )

    def test_transcript_is_frozen(self) -> None:
        t = Transcript(text="x", language="en", duration_seconds=1.0)
        with pytest.raises(ValidationError):
            t.text = "y"  # type: ignore[misc]

    def test_json_roundtrip_preserves_data(self) -> None:
        original = Transcript(
            text="hello world",
            language="en",
            duration_seconds=3.14,
            segments=[
                self._seg(0, 0.0, 1.5, "hello "),
                self._seg(1, 1.5, 3.14, "world"),
            ],
            model_name="large-v3-turbo",
            audio_filename="meeting.mp3",
            language_probability=0.99,
        )
        round_tripped = Transcript.model_validate_json(original.model_dump_json())
        assert round_tripped == original

    def test_json_roundtrip_accepts_payload_missing_optional_fields(self) -> None:
        """Forward-compat: an old saved JSON without the new fields still loads."""
        legacy_payload = (
            '{"text": "hi", "language": "en", "duration_seconds": 1.0, '
            '"segments": [], "model_name": null}'
        )
        t = Transcript.model_validate_json(legacy_payload)
        assert t.audio_filename is None
        assert t.language_probability is None
        # created_at gets a default; just check it's recent.
        assert datetime.now(UTC) - t.created_at < timedelta(seconds=5)
