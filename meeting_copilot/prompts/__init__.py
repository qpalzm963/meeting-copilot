"""Prompt templates for LLM-driven extraction.

Templates are kept in this package — separate from the orchestration code in
:mod:`meeting_copilot.extractor` — so they can be A/B-tested or swapped out
without touching call sites. Each module exposes a small set of
``build_*`` functions returning plain strings.
"""

from __future__ import annotations
