"""LLM-driven extraction package.

Public surface:
- :func:`~meeting_copilot.extractor.meeting_notes.extract_meeting_notes` —
  the only function the pipeline calls.
"""

from __future__ import annotations

from meeting_copilot.extractor.meeting_notes import extract_meeting_notes

__all__ = ["extract_meeting_notes"]
