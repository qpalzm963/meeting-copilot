"""Custom exception types for the meeting-copilot pipeline.

Each pipeline stage wraps its underlying errors in a domain-specific exception
so the CLI can distinguish failure modes via exit codes:

- ``STTError``: speech-to-text failed (corrupt audio, unsupported format, ...)
- ``LLMError``: LLM provider unreachable / timed out / refused
- ``ExtractionError``: LLM responded but output failed schema validation
- ``ConfigError``: settings malformed (e.g. unknown LLM_PROVIDER)
"""

from __future__ import annotations


class MeetingCopilotError(Exception):
    """Base class for all meeting-copilot exceptions."""


class ConfigError(MeetingCopilotError):
    """Raised when settings are invalid or required env vars are missing."""


class STTError(MeetingCopilotError):
    """Raised when speech-to-text transcription fails."""


class LLMError(MeetingCopilotError):
    """Raised when the LLM provider is unreachable or the call fails after retries."""


class ExtractionError(MeetingCopilotError):
    """Raised when the LLM responded but output failed schema validation after retry."""


class ProviderNotImplementedError(MeetingCopilotError):
    """Raised when ``LLM_PROVIDER`` selects a backend that is reserved for a future phase.

    Distinct from :class:`ConfigError` because the user has not misconfigured —
    they've selected a feature that hasn't been built yet. The CLI can map
    this to a different exit code so docs / monitoring can distinguish
    "fix your env" from "wait for a release".
    """
