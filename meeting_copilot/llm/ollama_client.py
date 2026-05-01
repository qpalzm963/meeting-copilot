"""Ollama LLM client implementing :class:`~meeting_copilot.llm.base.LLMClient`.

Why the OpenAI SDK against Ollama?
    Ollama 0.1.30+ exposes an OpenAI-compatible endpoint at
    ``http://localhost:11434/v1``. Reusing the official ``openai`` SDK
    means we get HTTP retries, streaming primitives, and rich error
    classes without writing our own HTTP client. The same code shape will
    later host Anthropic and OpenAI cloud backends.

Why JSON mode and not native schema enforcement?
    Ollama's JSON mode (``response_format={"type": "json_object"}``) only
    guarantees output is parseable JSON, not that it matches a schema.
    For schema correctness we rely on:

    1. The system prompt (built by :mod:`meeting_copilot.prompts.extract_meeting_notes`)
       embedding the schema and a few-shot example.
    2. A self-correction retry in
       :mod:`meeting_copilot.extractor.meeting_notes` when Pydantic
       validation fails.

    When we add cloud backends, those will use native structured-output
    APIs and skip the self-correction retry except as a safety net.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import openai

from meeting_copilot.config import Settings
from meeting_copilot.errors import LLMError
from meeting_copilot.llm.retry import llm_retrying

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


class OllamaClient:
    """LLM client backed by a local Ollama daemon via its OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:14b-instruct",
        timeout_s: float = 120.0,
    ) -> None:
        """Configure the client; no network I/O happens until :meth:`complete_json`.

        :param base_url: Root URL of Ollama's OpenAI-compatible endpoint.
            Should end with ``/v1`` (the SDK appends the path).
        :param model: Ollama model tag, e.g. ``"qwen2.5:14b-instruct"``.
            Must be already pulled (``ollama pull <model>``).
        :param timeout_s: Per-request timeout. Generous default to cover
            cold-start model load.
        """
        self._model = model
        self._timeout_s = timeout_s
        # ``api_key`` is unused by Ollama but the SDK requires a non-empty
        # value; pick a stable sentinel.
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key="ollama",
            timeout=timeout_s,
            max_retries=0,  # we handle retries via tenacity in llm_retrying().
        )

    # --- factory ---------------------------------------------------------

    @classmethod
    def from_settings(cls, settings: Settings) -> OllamaClient:
        """Build a client from a :class:`Settings` instance."""
        return cls(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        )

    # --- public API ------------------------------------------------------

    @property
    def model(self) -> str:
        """The Ollama model tag this client targets."""
        return self._model

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Issue a JSON-mode chat completion.

        ``json_schema`` is documented in :class:`LLMClient`. Ollama doesn't
        natively enforce schemas, so this client expects ``system`` to
        already contain a schema description (the prompt builder embeds one).
        The kwarg is still accepted so this method matches the Protocol;
        the value is unused for Ollama specifically but logged at DEBUG for
        observability.
        """
        logger.debug(
            "Ollama completion request: model=%s, system=%dch, user=%dch, schema_keys=%s",
            self._model,
            len(system),
            len(user),
            list(json_schema.get("properties", {})) if json_schema else [],
        )

        # Initialise to ``None`` so an unexpected retry-loop exit (e.g. tenacity
        # is reconfigured to ``reraise=False``) surfaces as a clear LLMError
        # rather than ``UnboundLocalError``.
        response: ChatCompletion | None = None
        try:
            for attempt in llm_retrying():
                with attempt:
                    response = self._client.chat.completions.create(
                        model=self._model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        response_format={"type": "json_object"},
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
        except openai.APIError as e:
            # Surface the upstream response body for diagnostics — bare ``str(e)``
            # only renders the HTTP status, hiding e.g. Ollama's ``"out of memory"``
            # error message from operators staring at logs.
            detail = ""
            if isinstance(e, openai.APIStatusError) and e.response is not None:
                body = e.response.text
                detail = f" body={body[:500]!r}"
            raise LLMError(
                f"Ollama request to model {self._model!r} failed: {e}{detail}"
            ) from e

        if response is None:
            raise LLMError("Ollama retry loop exited without producing a response")

        if not response.choices:
            raise LLMError("Ollama returned no choices")

        content = response.choices[0].message.content
        if content is None or not content.strip():
            raise LLMError("Ollama returned an empty completion")

        try:
            parsed: Any = json.loads(content)
        except json.JSONDecodeError as e:
            # JSON mode should make this near-impossible, but Ollama has had
            # bugs where it does emit text. Surface the partial output so
            # the user can debug.
            preview = content[:200] + ("…" if len(content) > 200 else "")
            raise LLMError(f"Ollama returned non-JSON content (preview: {preview!r}): {e}") from e

        if not isinstance(parsed, dict):
            raise LLMError(
                f"Ollama returned JSON but it is not an object "
                f"(got {type(parsed).__name__}): {content[:120]!r}"
            )

        logger.debug("Ollama completion ok: %d top-level keys", len(parsed))
        return parsed
