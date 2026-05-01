"""Shared pytest fixtures.

Phase 0 keeps this minimal — :func:`clear_settings_cache` resets the
``get_settings`` LRU cache between tests so env-var overrides take effect.

Phase 1+ will add ``FakeSTTEngine`` / ``FakeLLMClient`` / sample transcript
fixtures here.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from meeting_copilot.config import get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    """Reset the cached :class:`Settings` instance before each test.

    This lets individual tests use ``monkeypatch.setenv`` to override
    configuration without leaking state into sibling tests.
    """
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
