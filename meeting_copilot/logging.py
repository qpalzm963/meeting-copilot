"""Logging setup — stdlib :mod:`logging` with a Rich handler for colourised output.

Modules call :func:`configure_logging` once (typically from the CLI / API entry
point) and then use ``logging.getLogger(__name__)`` as usual.

Privacy note: this configuration does NOT log transcript bodies. Modules
emitting transcript content should log the length / segment count only,
unless the caller has opted into ``--verbose`` / ``DEBUG`` level.
"""

from __future__ import annotations

import logging

from rich.logging import RichHandler


def configure_logging(level: str = "INFO") -> None:
    """Install a Rich-formatted handler on the root logger.

    Idempotent: calling more than once will replace existing handlers with
    a fresh Rich handler at the given level.

    :param level: Root log level, e.g. ``"INFO"`` or ``"DEBUG"``.
    """
    root = logging.getLogger()
    # Wipe existing handlers so re-configuration takes effect (e.g. in tests).
    for h in list(root.handlers):
        root.removeHandler(h)

    handler = RichHandler(
        rich_tracebacks=True,
        show_time=True,
        show_path=False,
        markup=False,
    )
    handler.setFormatter(logging.Formatter(fmt="%(message)s", datefmt="[%X]"))

    root.addHandler(handler)
    root.setLevel(level.upper())
