"""Pydantic schemas shared across the meeting-copilot pipeline.

These models are the *wire format* between pipeline stages — STT produces
:class:`Transcript`, the extractor consumes it and produces
:class:`MeetingNotes` (Phase 2). Keep them stable; CLI / API / Bot all
depend on this shape.

**Forward-compatibility contract**:
    Adding new *optional* fields (with sensible defaults) is fine — older
    JSON files saved to disk by Phase 4 will continue to deserialise.
    Renaming or removing an existing field is a breaking change and
    requires bumping the schema version.

Design choices:

- Models are :class:`BaseModel` (not :class:`dataclass`) so we get JSON
  round-tripping for free — useful for caching transcripts to disk and
  for the future FastAPI layer.
- ``model_config = ConfigDict(frozen=True)`` makes instances hashable and
  forbids accidental mutation downstream. Mutate by ``model_copy(update={...})``.
- Field ordering inside the file: smallest leaf models first
  (:class:`Segment`), composites last (:class:`Transcript`).
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Segment(BaseModel):
    """A single timestamped chunk of speech produced by the STT engine.

    ``start`` / ``end`` are seconds from the start of the audio. ``id``
    mirrors the upstream Whisper segment index — opaque, but stable for
    a given audio file and model.
    """

    model_config = ConfigDict(frozen=True)

    id: int = Field(ge=0, description="Engine-provided segment index, ≥ 0.")
    start: float = Field(ge=0.0, description="Start offset in seconds.")
    end: float = Field(ge=0.0, description="End offset in seconds.")
    text: str = Field(description="Transcribed text for this segment.")

    @model_validator(mode="after")
    def _check_time_window(self) -> Segment:
        """Reject segments whose end precedes the start.

        Equal start/end is permitted to allow zero-length segments produced
        by Whisper when VAD trims silence.
        """
        if self.end < self.start:
            raise ValueError(f"Segment end ({self.end}) must be >= start ({self.start})")
        return self


def _utc_now() -> datetime:
    """Timezone-aware UTC ``datetime.now``; named so Pydantic's repr stays clean."""
    return datetime.now(UTC)


class Transcript(BaseModel):
    """A full transcription result, produced by an :class:`~meeting_copilot.stt.base.STTEngine`.

    All fields after ``segments`` are *optional* and may be ``None`` when the
    backend doesn't supply them. They exist so downstream phases (FastAPI
    job storage, CLI output formatting, GitLab issue links) can rely on a
    stable schema without adding new fields piecewise as needs arise.
    """

    model_config = ConfigDict(frozen=True)

    text: str = Field(description="Full transcript text, all segments concatenated.")
    language: str = Field(
        description="Detected (or hinted) language as ISO 639-1, e.g. 'zh', 'en'."
    )
    duration_seconds: float = Field(
        ge=0.0, description="Audio duration in seconds, as reported by the engine."
    )
    segments: list[Segment] = Field(
        default_factory=list,
        description="Timestamped segments. May be empty for very short clips.",
    )

    # Provenance / forward-compat fields. Optional so older saved JSON still
    # deserialises cleanly when more fields are added in future phases.
    model_name: str | None = Field(
        default=None,
        description="STT model identifier (e.g. 'large-v3-turbo'). For provenance.",
    )
    audio_filename: str | None = Field(
        default=None,
        description="Original audio file name (basename only, no path). "
        "Phase 5 connectors use this to link issues back to source recordings.",
    )
    language_probability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="STT engine's confidence in language detection, 0..1. "
        "``None`` when the engine doesn't expose it.",
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp when this transcript was produced.",
    )

    @field_validator("language")
    @classmethod
    def _normalise_language(cls, v: str) -> str:
        """Lowercase the language code so 'ZH' and 'zh' compare equal."""
        return v.lower().strip()

    @model_validator(mode="after")
    def _check_segments_monotonic(self) -> Transcript:
        """Segments must be ordered by start time, non-overlapping starts."""
        for prev, curr in zip(self.segments, self.segments[1:], strict=False):
            if curr.start < prev.start:
                raise ValueError(
                    "Segments must be in chronological order; "
                    f"segment id={curr.id} starts at {curr.start} "
                    f"but previous segment id={prev.id} starts at {prev.start}"
                )
        return self


# Marker the LLM (and Phase 5 connectors) use when the meeting did not specify
# a deadline. Kept as a constant so prompt builders, validators, and rendering
# code agree.
DUE_DATE_TBD = "TBD"
"""Sentinel value used in :attr:`ActionItem.due_date` when no date was given."""

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ActionItem(BaseModel):
    """A single TODO extracted from a meeting transcript.

    Owner, task, and due_date are all free-text strings (not enums or dates)
    so the LLM has room to express what was actually said. Phase 5 connectors
    (GitLab/Jira) consume these and resolve owners against ``owners.yaml``;
    they treat ``due_date`` as opaque text unless it matches ISO 8601.
    """

    model_config = ConfigDict(frozen=True)

    owner: str = Field(
        min_length=1,
        description="Person responsible. Free text in 繁體中文; '未指派' when none was named.",
    )
    task: str = Field(
        min_length=1,
        description="Task description in 繁體中文.",
    )
    due_date: str = Field(
        default=DUE_DATE_TBD,
        min_length=1,
        description="ISO 8601 date 'YYYY-MM-DD' if a specific date was given, "
        "the literal string 'TBD' when none was mentioned, or a free-text "
        "Chinese phrase like '下週五前' when the speaker used relative timing.",
    )

    @field_validator("owner", "task", "due_date")
    @classmethod
    def _strip_and_require_nonblank(cls, v: str) -> str:
        """Strip incidental whitespace and reject whitespace-only inputs.

        LLMs sometimes pad fields with leading/trailing spaces; ``min_length=1``
        in Pydantic v2 runs *before* this validator, so it would accept
        ``"   "`` as length 3. We re-check after stripping.
        """
        stripped = v.strip()
        if not stripped:
            raise ValueError("must not be blank or whitespace-only")
        return stripped

    @property
    def has_iso_due_date(self) -> bool:
        """``True`` if :attr:`due_date` *parses* as an ISO 8601 calendar date.

        Stricter than the regex used internally — values like ``"2026-13-99"``
        match the regex but are rejected by :meth:`date.fromisoformat` and
        thus return ``False`` here. Phase 5 connectors should prefer
        :attr:`parsed_due_date` (which returns ``None`` rather than a bool)
        so they don't have to re-parse.
        """
        return self.parsed_due_date is not None

    @property
    def parsed_due_date(self) -> date | None:
        """The :class:`datetime.date` for an ISO 8601 ``due_date``, else ``None``.

        Returns ``None`` for ``"TBD"``, free-text Chinese phrases, or any
        string that doesn't pass :meth:`date.fromisoformat`. Phase 5
        GitLab/Jira connectors use this to decide whether to populate the
        issue's deadline field.
        """
        # Cheap regex pre-filter avoids the cost of try/except on the common
        # "TBD" and Chinese-phrase paths.
        if not _ISO_DATE_RE.match(self.due_date):
            return None
        try:
            return date.fromisoformat(self.due_date)
        except ValueError:
            return None


class MeetingNotes(BaseModel):
    """Structured meeting notes — the contract between Phase 2 (LLM) and Phase 3 (CLI).

    The schema is intentionally narrow to make LLM compliance easy: a fixed
    set of summary bullets plus a list of action items, both in 繁體中文 by
    default. ``language`` is metadata; it does not gate validation.
    """

    model_config = ConfigDict(frozen=True)

    summary_bullets: list[str] = Field(
        min_length=1,
        max_length=7,
        description="Concise meeting takeaways. Aim for 5 bullets; "
        "1-7 are accepted to avoid forcing the LLM to fabricate content "
        "for short meetings.",
    )
    action_items: list[ActionItem] = Field(
        default_factory=list,
        description="Discrete TODOs with owner / task / due_date.",
    )
    language: str = Field(
        default="zh-Hant",
        description="Output language tag (BCP-47). Default 繁體中文.",
    )
    extracted_at: datetime = Field(
        default_factory=_utc_now,
        description="UTC timestamp when the LLM produced these notes. "
        "Phase 4 job storage relies on this for audit ordering.",
    )

    @field_validator("summary_bullets", mode="after")
    @classmethod
    def _strip_and_drop_empty(cls, v: list[str]) -> list[str]:
        """Strip whitespace and reject empty bullets after the strip."""
        cleaned = [s.strip() for s in v]
        if any(not s for s in cleaned):
            raise ValueError("summary_bullets must not contain empty strings")
        return cleaned
