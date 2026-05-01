"""Output formatters.

Phase 3 ships :func:`~meeting_copilot.formatters.markdown.to_markdown`. Future
phases may add JSON / HTML / Slack-blockkit formatters; each lives in its
own module here.
"""

from __future__ import annotations

from meeting_copilot.formatters.markdown import to_markdown

__all__ = ["to_markdown"]
