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

from meeting_copilot.models import (
    DUE_DATE_TBD,
    ActionItem,
    MeetingNotes,
    Segment,
    Transcript,
)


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
        Transcript(text="x", language="en", duration_seconds=1.0, language_probability=0.0)
        Transcript(text="x", language="en", duration_seconds=1.0, language_probability=1.0)
        with pytest.raises(ValidationError):
            Transcript(text="x", language="en", duration_seconds=1.0, language_probability=1.5)
        with pytest.raises(ValidationError):
            Transcript(text="x", language="en", duration_seconds=1.0, language_probability=-0.1)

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


# --- Phase 2 additions ------------------------------------------------------


class TestActionItem:
    def test_minimal_valid_action_item(self) -> None:
        a = ActionItem(owner="小明", task="完成登入 API")
        assert a.owner == "小明"
        assert a.task == "完成登入 API"
        assert a.due_date == DUE_DATE_TBD

    def test_due_date_defaults_to_tbd_constant(self) -> None:
        a = ActionItem(owner="小明", task="x")
        assert a.due_date == "TBD"

    def test_iso_due_date_detected(self) -> None:
        a = ActionItem(owner="小明", task="x", due_date="2026-05-15")
        assert a.has_iso_due_date is True

    def test_relative_due_date_not_iso(self) -> None:
        a = ActionItem(owner="小明", task="x", due_date="下週五前")
        assert a.has_iso_due_date is False

    def test_tbd_is_not_iso(self) -> None:
        assert ActionItem(owner="x", task="x").has_iso_due_date is False

    def test_malformed_iso_not_iso(self) -> None:
        for bad in ["2026/05/15", "26-05-15", "2026-5-15", "5/15/2026"]:
            assert ActionItem(owner="x", task="x", due_date=bad).has_iso_due_date is False

    def test_invalid_calendar_iso_rejected(self) -> None:
        """Phase 2 review #8: calendar validity matters too."""
        from datetime import date

        # Shape passes regex; date.fromisoformat rejects → has_iso_due_date is False.
        a = ActionItem(owner="x", task="x", due_date="2026-13-99")
        assert a.has_iso_due_date is False
        assert a.parsed_due_date is None

        # And valid ISO produces a proper date object.
        a2 = ActionItem(owner="x", task="x", due_date="2026-05-15")
        assert a2.parsed_due_date == date(2026, 5, 15)

    def test_parsed_due_date_for_non_iso(self) -> None:
        """Free Chinese phrases and TBD return None — Phase 5 connectors rely on this."""
        assert ActionItem(owner="x", task="x", due_date="下週五前").parsed_due_date is None
        assert ActionItem(owner="x", task="x", due_date="TBD").parsed_due_date is None

    def test_owner_strip(self) -> None:
        a = ActionItem(owner="  小明  ", task="x")
        assert a.owner == "小明"

    def test_empty_owner_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ActionItem(owner="", task="x")

    def test_empty_task_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ActionItem(owner="x", task="")

    def test_whitespace_only_due_date_rejected(self) -> None:
        # The strip validator runs first; result is empty string; min_length=1 fails.
        with pytest.raises(ValidationError):
            ActionItem(owner="x", task="x", due_date="   ")

    def test_action_item_is_frozen(self) -> None:
        a = ActionItem(owner="小明", task="x")
        with pytest.raises(ValidationError):
            a.owner = "y"  # type: ignore[misc]


class TestMeetingNotes:
    def _items(self) -> list[ActionItem]:
        return [ActionItem(owner="小明", task="完成 API")]

    def test_minimal_valid_meeting_notes(self) -> None:
        n = MeetingNotes(
            summary_bullets=["a", "b", "c"],
            action_items=self._items(),
        )
        assert len(n.summary_bullets) == 3
        assert n.language == "zh-Hant"
        assert n.extracted_at.tzinfo is UTC

    def test_default_extracted_at_is_utc_now(self) -> None:
        before = datetime.now(UTC)
        n = MeetingNotes(summary_bullets=["a"], action_items=[])
        after = datetime.now(UTC)
        assert before <= n.extracted_at <= after

    def test_one_summary_bullet_is_allowed(self) -> None:
        # Phase 2 review #7: short standups produce few bullets; we don't
        # force the LLM to fabricate. min_length=1.
        n = MeetingNotes(summary_bullets=["only takeaway"], action_items=[])
        assert len(n.summary_bullets) == 1

    def test_empty_summary_bullets_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MeetingNotes(summary_bullets=[], action_items=[])

    def test_too_many_summary_bullets_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MeetingNotes(summary_bullets=[f"b{i}" for i in range(8)], action_items=[])

    def test_summary_bullets_stripped(self) -> None:
        n = MeetingNotes(
            summary_bullets=["  a  ", "b", "c"],
            action_items=[],
        )
        assert n.summary_bullets[0] == "a"

    def test_empty_summary_bullet_rejected(self) -> None:
        with pytest.raises(ValidationError, match="empty"):
            MeetingNotes(
                summary_bullets=["a", "  ", "c"],  # whitespace strips to empty
                action_items=[],
            )

    def test_action_items_default_to_empty_list(self) -> None:
        n = MeetingNotes(summary_bullets=["a", "b", "c"])
        assert n.action_items == []

    def test_meeting_notes_is_frozen(self) -> None:
        n = MeetingNotes(summary_bullets=["a", "b", "c"], action_items=[])
        with pytest.raises(ValidationError):
            n.language = "en"  # type: ignore[misc]

    def test_json_roundtrip_preserves_data(self) -> None:
        original = MeetingNotes(
            summary_bullets=["重點 1", "重點 2", "重點 3"],
            action_items=[
                ActionItem(owner="小明", task="完成 API", due_date="2026-05-15"),
                ActionItem(owner="未指派", task="等回覆", due_date="TBD"),
            ],
            language="zh-Hant",
        )
        round_tripped = MeetingNotes.model_validate_json(original.model_dump_json())
        assert round_tripped == original

    def test_schema_is_pydantic_compatible(self) -> None:
        # The extractor uses model_json_schema(); make sure it produces a dict
        # with the keys the prompt builder expects to embed.
        schema = MeetingNotes.model_json_schema()
        assert "properties" in schema
        assert "summary_bullets" in schema["properties"]
        assert "action_items" in schema["properties"]
