"""LLM backend Protocol.

The extractor depends on this Protocol, *not* on any concrete client, so
swapping providers (Ollama → cloud Claude/OpenAI later) is a one-file change
in ``meeting_copilot/llm/`` plus a new branch in :func:`get_llm_client`.

A backend MUST:

1. Be constructible with no required arguments beyond what its own
   ``from_settings(settings)`` classmethod can supply.
2. Wrap its native errors in :class:`~meeting_copilot.errors.LLMError` so
   the CLI / API gets a single failure surface.
3. Return a JSON-decoded ``dict`` from :meth:`complete_json`. Callers do
   their own Pydantic validation on the returned dict — backends are not
   responsible for schema correctness, only for "produced valid JSON".

The Protocol is *not* ``runtime_checkable``: see the equivalent note in
``meeting_copilot/stt/base.py``.

----

**ADRs (decisions baked in here, recorded so Phase 7+ doesn't re-litigate)**

ADR-1: This Protocol is **synchronous**. Phase 4 (FastAPI) will run
extraction in a worker thread (``asyncio.to_thread``) rather than thread an
async-coloured Protocol throughout. We can add a sibling ``AsyncLLMClient``
later if/when single-call latency under concurrency demands it; until then
the simpler sync surface wins.

ADR-2: The ``complete_json`` signature is **lowest-common-denominator with
Ollama**. Real cloud backends will need provider-specific knobs:

- Anthropic tool-use needs ``tool_name``, ``tool_description``, and
  produces a ``tool_use`` content block to unwrap.
- OpenAI strict structured outputs needs
  ``response_format={"type": "json_schema", ..., "strict": true}`` plus
  schema massaging (``additionalProperties: false`` and all fields
  ``required``).

Phase 7 (cloud backends) will introduce a richer
``complete_structured(messages, output_schema, options)`` API — likely as
a new method on the same Protocol, leaving ``complete_json`` for backends
that genuinely only have JSON mode. Tagged here so the next reviewer sees
the plan.
"""

from __future__ import annotations

from typing import Any, Protocol


class LLMClient(Protocol):
    """Issue a structured-output completion against an LLM provider."""

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Send ``system`` + ``user`` to the LLM and return a parsed JSON object.

        :param system: The system / instructions message.
        :param user: The user message.
        :param json_schema: Output JSON schema (typically from
            ``MeetingNotes.model_json_schema()``). Backends with native
            structured-output support pass this to the provider; backends
            without (e.g. Ollama) embed it in the system prompt as text.
        :param max_tokens: Upper bound on output tokens. Defaults to 4096
            which fits a 5-bullet meeting summary plus 10-20 action items.
        :param temperature: Sampling temperature. ``0.0`` for deterministic
            extraction.
        :raises ~meeting_copilot.errors.LLMError: on provider unavailability
            or non-JSON output. Schema-mismatch errors are *not* raised
            here — the caller validates the dict against ``json_schema``.
        """
        ...
