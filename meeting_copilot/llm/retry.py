"""Retry policy for LLM provider calls.

Centralised here so all backends share the same retry semantics — and so
tests can monkeypatch a single point if they want to disable retry / shorten
backoff.

Policy:
    - Up to 3 attempts (1 initial + 2 retries).
    - Exponential backoff: 1s, 2s, 4s.
    - Retry only on transport-level failures (connection refused, timeout,
      transient HTTP 5xx). Do NOT retry on:
        - 4xx errors (bad request — retrying won't help)
        - JSONDecodeError (the model needs a different prompt, not a retry)

Local Ollama has no rate limits but the daemon may be cold-starting (loading
the model takes 5-30s on first request); the retry interval covers the
typical load time.
"""

from __future__ import annotations

import logging

import openai
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


# Exception classes worth retrying. These are all "the network or daemon hiccupped"
# kinds of errors — never schema or prompt issues.
#
# We list ``openai.*`` exceptions only because the OpenAI SDK wraps every
# transport error: ``httpx.ConnectError`` becomes ``openai.APIConnectionError``,
# ``httpx.TimeoutException`` becomes ``openai.APITimeoutError``. Listing
# ``httpx.*`` here would be dead code given our current backends.
# Future raw-httpx backends should declare their own retryable set in their
# own retry helper rather than expanding this tuple.
_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,  # 5xx
)


def llm_retrying() -> Retrying:
    """Return a configured :class:`tenacity.Retrying` instance.

    Usage::

        for attempt in llm_retrying():
            with attempt:
                response = client.do_thing()

    Each retry logs a warning at ``before_sleep`` so cold-start delays are
    visible without being verbose on the happy path.
    """
    return Retrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
