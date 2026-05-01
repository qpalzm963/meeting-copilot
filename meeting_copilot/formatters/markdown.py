"""Render :class:`MeetingNotes` as Markdown for the MVP CLI output.

Design choices
==============

- **Pure function**: :func:`to_markdown` takes models and returns a string;
  no I/O. Callers (CLI, future API, future bot) decide where the bytes go.
- **Stable output**: deterministic for a given input. We pin the template
  via golden-file tests so prompt-tuning doesn't accidentally reshape the
  Markdown.
- **Pipe-safe table cells**: ``ActionItem`` fields are free text and
  occasionally contain ``|``, which would break the GFM table. We escape
  to ``\\|`` per the CommonMark / GFM convention.
- **Optional transcript**: when included it lives inside an HTML
  ``<details>`` block — collapsible in GitHub / Notion / VS Code preview,
  inert plain text everywhere else. Audio metadata (duration, language)
  comes from the :class:`Transcript`; without one we still produce the
  summary + action items.

The output language follows the meeting (繁體中文 by default), but the
section headings are also Chinese — Phase 5 connectors will read these
back, so changing the headings is a breaking change.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime

from meeting_copilot.models import ActionItem, MeetingNotes, Transcript

# Section headings — exposed as constants because Phase 5 (issue connectors)
# may parse the rendered Markdown. Treat changes here as wire-format changes.
HEADING_SUMMARY = "## 重點摘要"
HEADING_ACTION_ITEMS = "## Action Items"
HEADING_TRANSCRIPT = "## 完整逐字稿"

_NO_ACTION_ITEMS = "_(本次會議沒有具體的 Action Items)_"


def to_markdown(
    notes: MeetingNotes,
    *,
    source_filename: str,
    transcript: Transcript | None = None,
    include_transcript: bool = True,
    now: datetime | None = None,
) -> str:
    """Render ``notes`` (and optionally ``transcript``) as a Markdown string.

    :param notes: The structured meeting notes from the LLM extractor.
    :param source_filename: Display name shown in the H1, typically the
        original audio file's basename.
    :param transcript: When provided, its duration / language / detected
        language probability are surfaced in the metadata block, and (if
        ``include_transcript`` is ``True``) the full text is appended in a
        ``<details>`` block.
    :param include_transcript: ``False`` omits the transcript section even
        when ``transcript`` is supplied. Useful for slim outputs that
        downstream connectors will paste into ticketing systems.
    :param now: Override for the "產生時間" timestamp. Tests pass a fixed
        ``datetime`` for golden-file determinism; production passes ``None``.
    """
    parts: list[str] = []

    title = source_filename.strip() or "(untitled)"
    parts.append(f"# 會議摘要 — {_md_inline_safe(title)}")
    parts.append("")
    parts.extend(_metadata_lines(notes=notes, transcript=transcript, now=now))
    parts.append("")
    parts.append(HEADING_SUMMARY)
    parts.append("")
    parts.extend(f"- {_md_inline_safe(b)}" for b in notes.summary_bullets)
    parts.append("")
    parts.append(HEADING_ACTION_ITEMS)
    parts.append("")
    parts.extend(_action_items_table(notes.action_items))

    if transcript is not None and include_transcript:
        parts.append("")
        parts.append(HEADING_TRANSCRIPT)
        parts.append("")
        parts.extend(_transcript_block(transcript))

    # Single trailing newline, no trailing blank line.
    return "\n".join(parts).rstrip() + "\n"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _metadata_lines(
    *,
    notes: MeetingNotes,
    transcript: Transcript | None,
    now: datetime | None,
) -> list[str]:
    """Build the bulleted metadata block right under the H1."""
    lines: list[str] = []
    if transcript is not None:
        lines.append(f"- 錄音時長: {_format_duration(transcript.duration_seconds)}")
        lines.append(f"- 語言: {transcript.language}")
    # Render the timestamp deterministically: ``%Z`` is locale-dependent
    # (some platforms emit "Coordinated Universal Time" for UTC). We pin
    # the literal "UTC" so Phase 5 connectors can parse this back.
    ts = (now or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"- 產生時間: {ts} UTC")
    lines.append(f"- 摘要語言: {notes.language}")
    return lines


def _action_items_table(items: list[ActionItem]) -> list[str]:
    """Render Action Items as a GFM table, or a placeholder if empty."""
    if not items:
        return [_NO_ACTION_ITEMS]
    lines = [
        "| 負責人 | 任務內容 | 截止日期 |",
        "|--------|----------|----------|",
    ]
    for item in items:
        lines.append(
            "| "
            + _md_table_cell(item.owner)
            + " | "
            + _md_table_cell(item.task)
            + " | "
            + _md_table_cell(item.due_date)
            + " |"
        )
    return lines


def _transcript_block(transcript: Transcript) -> list[str]:
    """Render the full transcript inside a ``<details>`` block.

    Most renderers (GitHub, GitLab, Obsidian, VS Code preview) collapse it
    by default; plain-text readers see the labelled section as ordinary
    prose.

    **Security**: the transcript text is HTML-escaped before being placed
    inside the ``<details>`` element. Whisper output is plain text, but
    a meeting that included someone literally pronouncing "less-than
    slash details" — or, more realistically, a Phase 6 bot processing
    user-uploaded audio — could otherwise inject closing tags / scripts
    that escape the wrapper and corrupt the document on
    Markdown-renders-HTML platforms (GitHub / GitLab / Notion).
    """
    body = transcript.text.strip()
    safe = html.escape(body) if body else "(無逐字稿內容)"
    return [
        "<details>",
        "<summary>展開逐字稿</summary>",
        "",
        safe,
        "",
        "</details>",
    ]


def _md_inline_safe(s: str) -> str:
    """Strip trailing whitespace from a single-line Markdown segment.

    We don't HTML-escape (Markdown handles ``<``/``>`` in headings fine);
    we just collapse internal newlines that would silently break headings
    or bullets.
    """
    return s.replace("\r\n", " ").replace("\n", " ").strip()


def _md_table_cell(s: str) -> str:
    """Escape ``|`` and collapse newlines for a single GFM table cell.

    ``|`` is the table column delimiter; an unescaped one would push later
    cells into new columns. Per the GFM spec, ``\\|`` is the escape.
    Newlines also break tables; convert them to ``<br>`` so multi-sentence
    tasks render reasonably.
    """
    escaped = s.replace("\\", "\\\\").replace("|", "\\|")
    return escaped.replace("\r\n", "<br>").replace("\n", "<br>").strip()


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as ``HH:MM:SS`` (or ``MM:SS`` if < 1h)."""
    total = round(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"
