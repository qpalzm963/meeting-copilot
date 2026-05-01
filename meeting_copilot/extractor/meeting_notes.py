"""LLM-driven meeting-notes extraction.

This module orchestrates a single pipeline stage:

    Transcript → LLMClient.complete_json → Pydantic validation → MeetingNotes

When the LLM's first response fails Pydantic validation, we issue exactly
**one** correction prompt that includes the bad output and the validation
error. If that also fails, we raise :class:`ExtractionError` rather than
loop indefinitely.

Why one retry, not three?
    Two retries doubles latency for the long tail without much win — Qwen
    2.5 14B has a ~95%+ first-attempt schema-conformance rate on this task
    once the few-shot example is in the prompt. When it does fail, the
    correction retry succeeds in our experience >80% of the time. Beyond
    that the model is genuinely confused about the input and more retries
    just burn tokens.
"""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from meeting_copilot.errors import ExtractionError
from meeting_copilot.llm.base import LLMClient
from meeting_copilot.models import MeetingNotes, Transcript
from meeting_copilot.prompts.extract_meeting_notes import (
    build_correction_user_prompt,
    build_system_prompt,
    build_user_prompt,
)

logger = logging.getLogger(__name__)

# Policy values for LLM completion. Pinned here (not via Protocol defaults)
# so a future cloud client can't silently change extraction behaviour by
# adjusting its own defaults. If you change these, update the test that
# asserts the extractor sends them on every call.
_DEFAULT_MAX_TOKENS = 4096
_DEFAULT_TEMPERATURE = 0.0


def extract_meeting_notes(
    transcript: Transcript,
    client: LLMClient,
) -> MeetingNotes:
    """Extract structured :class:`MeetingNotes` from a :class:`Transcript`.

    :param transcript: The full transcribed audio. Only ``transcript.text``
        is sent to the LLM; segments and metadata stay local.
    :param client: Any :class:`LLMClient` (real Ollama or a fake in tests).
    :raises ~meeting_copilot.errors.ExtractionError: if the LLM's output
        fails schema validation twice (initial + one self-correction).
        The CLI maps this to a non-zero exit code.
    :raises ~meeting_copilot.errors.LLMError: if the LLM provider is
        unreachable or returns non-JSON. Propagated from the client.
    """
    schema = MeetingNotes.model_json_schema()
    system_prompt = build_system_prompt(schema)
    user_prompt = build_user_prompt(transcript.text)

    logger.info(
        "Extracting meeting notes (transcript=%dch, language=%s)",
        len(transcript.text),
        transcript.language,
    )

    # --- attempt 1 -------------------------------------------------------
    raw = client.complete_json(
        system=system_prompt,
        user=user_prompt,
        json_schema=schema,
        max_tokens=_DEFAULT_MAX_TOKENS,
        temperature=_DEFAULT_TEMPERATURE,
    )

    try:
        notes = MeetingNotes.model_validate(raw)
    except ValidationError as first_error:
        logger.warning("First extraction failed schema validation; retrying with self-correction")
        notes = _retry_with_self_correction(
            client=client,
            transcript_text=transcript.text,
            system_prompt=system_prompt,
            schema=schema,
            previous_raw=raw,
            previous_error=first_error,
        )

    logger.info(
        "Extraction ok: %d bullets, %d action items",
        len(notes.summary_bullets),
        len(notes.action_items),
    )
    return notes


def _retry_with_self_correction(
    *,
    client: LLMClient,
    transcript_text: str,
    system_prompt: str,
    schema: dict[str, object],
    previous_raw: dict[str, object],
    previous_error: ValidationError,
) -> MeetingNotes:
    """Send a single correction prompt; raise :class:`ExtractionError` if it also fails.

    Kept as a separate function so the happy path of
    :func:`extract_meeting_notes` reads top-to-bottom without nesting.
    """
    correction_user = build_correction_user_prompt(
        transcript_text=transcript_text,
        previous_output=json.dumps(previous_raw, indent=2, ensure_ascii=False),
        validation_error=str(previous_error),
    )

    raw = client.complete_json(
        system=system_prompt,
        user=correction_user,
        json_schema=schema,
        max_tokens=_DEFAULT_MAX_TOKENS,
        temperature=_DEFAULT_TEMPERATURE,
    )

    try:
        return MeetingNotes.model_validate(raw)
    except ValidationError as second_error:
        raise ExtractionError(
            "LLM output failed schema validation after self-correction retry. "
            f"Final error: {second_error}"
        ) from second_error
