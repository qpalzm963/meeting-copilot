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

from datetime import UTC, datetime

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
