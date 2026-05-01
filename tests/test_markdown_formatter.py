"""Tests for :mod:`meeting_copilot.formatters.markdown`.

The Markdown output is part of the user-facing contract — Phase 5
connectors will parse it, so changes here are wire-format changes. We
pin the exact output via golden-file tests against fixed inputs.

Coverage:

- Golden-file: a representative ``MeetingNotes`` + ``Transcript`` →
  expected Markdown string, byte-for-byte.
- Pipe escaping in action item cells (``|`` is the GFM column delimiter).
- Backslash escaping (must be doubled before ``|`` is escaped).
- Newlines inside cells render as ``<br>`` rather than splitting the row.
- ``include_transcript=False`` omits the transcript section.
- ``transcript=None`` omits both the metadata duration/language and the
  transcript section.
- Empty ``action_items`` produce a friendly placeholder instead of a
  blank table.
- Section headings exposed as constants are present.
"""

from __future__ import annotations

from datetime import UTC, datetime

from meeting_copilot.formatters.markdown import (
    HEADING_ACTION_ITEMS,
    HEADING_SUMMARY,
    HEADING_TRANSCRIPT,
    to_markdown,
)
from meeting_copilot.models import ActionItem, MeetingNotes, Segment, Transcript

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_FIXED_NOW = datetime(2026, 5, 1, 12, 34, 56, tzinfo=UTC)


def _notes() -> MeetingNotes:
    return MeetingNotes(
        summary_bullets=[
            "下週五前要完成登入 API",
            "行銷預算尚在等主管回覆",
            "下個月開始整合測試",
        ],
        action_items=[
            ActionItem(owner="小明", task="完成登入 API", due_date="2026-05-15"),
            ActionItem(owner="未指派", task="等待主管回覆行銷預算", due_date="TBD"),
        ],
        language="zh-Hant",
    )


def _transcript() -> Transcript:
    return Transcript(
        text="今天會議重點。請小明下週五前完成登入 API。",
        language="zh",
        duration_seconds=185.0,
        segments=[
            Segment(id=0, start=0.0, end=185.0, text="今天會議重點。請小明下週五前完成登入 API。")
        ],
        model_name="large-v3-turbo",
        audio_filename="meeting.mp3",
        language_probability=0.99,
    )


class TestGoldenFile:
    """Pin the full rendered output against fixed input."""

    def test_full_output_matches_golden(self) -> None:
        result = to_markdown(
            _notes(),
            source_filename="meeting.mp3",
            transcript=_transcript(),
            include_transcript=True,
            now=_FIXED_NOW,
        )
        expected = (
            "# 會議摘要 — meeting.mp3\n"
            "\n"
            "- 錄音時長: 03:05\n"
            "- 語言: zh\n"
            "- 產生時間: 2026-05-01 12:34:56 UTC\n"
            "- 摘要語言: zh-Hant\n"
            "\n"
            "## 重點摘要\n"
            "\n"
            "- 下週五前要完成登入 API\n"
            "- 行銷預算尚在等主管回覆\n"
            "- 下個月開始整合測試\n"
            "\n"
            "## Action Items\n"
            "\n"
            "| 負責人 | 任務內容 | 截止日期 |\n"
            "|--------|----------|----------|\n"
            "| 小明 | 完成登入 API | 2026-05-15 |\n"
            "| 未指派 | 等待主管回覆行銷預算 | TBD |\n"
            "\n"
            "## 完整逐字稿\n"
            "\n"
            "<details>\n"
            "<summary>展開逐字稿</summary>\n"
            "\n"
            "今天會議重點。請小明下週五前完成登入 API。\n"
            "\n"
            "</details>\n"
        )
        assert result == expected


class TestStructuralInvariants:
    def test_section_headings_present(self) -> None:
        out = to_markdown(_notes(), source_filename="x.mp3", now=_FIXED_NOW)
        assert HEADING_SUMMARY in out
        assert HEADING_ACTION_ITEMS in out

    def test_transcript_heading_omitted_when_no_transcript(self) -> None:
        out = to_markdown(_notes(), source_filename="x.mp3", transcript=None, now=_FIXED_NOW)
        assert HEADING_TRANSCRIPT not in out
        # Audio metadata (duration / detected language) is sourced from the
        # transcript; without one those bullet lines should not appear.
        assert "- 錄音時長:" not in out
        assert "- 語言: " not in out
        # The "摘要語言" line about MeetingNotes.language is unrelated and stays.
        assert "- 摘要語言: zh-Hant" in out

    def test_transcript_section_omitted_when_include_transcript_false(self) -> None:
        out = to_markdown(
            _notes(),
            source_filename="x.mp3",
            transcript=_transcript(),
            include_transcript=False,
            now=_FIXED_NOW,
        )
        # Duration and language metadata still appear because the transcript was supplied.
        assert "錄音時長: 03:05" in out
        # But the transcript body section itself is absent.
        assert HEADING_TRANSCRIPT not in out
        assert "<details>" not in out

    def test_output_ends_with_single_newline(self) -> None:
        out = to_markdown(_notes(), source_filename="x.mp3", now=_FIXED_NOW)
        assert out.endswith("\n")
        assert not out.endswith("\n\n")


class TestActionItemEscaping:
    def test_pipe_in_task_is_escaped(self) -> None:
        notes = MeetingNotes(
            summary_bullets=["a"],
            action_items=[
                ActionItem(owner="小明", task="處理 TODO | FIXME", due_date="TBD"),
            ],
        )
        out = to_markdown(notes, source_filename="x.mp3", now=_FIXED_NOW)
        # The literal pipe inside the cell should be backslash-escaped, not
        # spawning a new column.
        assert r"處理 TODO \| FIXME" in out
        # Each row must still have exactly 4 pipes (3 cells + leading/trailing).
        for line in out.splitlines():
            if line.startswith("| 小明 "):
                assert line.count("|") - line.count(r"\|") == 4

    def test_pipe_in_owner_is_escaped(self) -> None:
        notes = MeetingNotes(
            summary_bullets=["a"],
            action_items=[ActionItem(owner="A|B", task="x", due_date="TBD")],
        )
        out = to_markdown(notes, source_filename="x.mp3", now=_FIXED_NOW)
        assert r"A\|B" in out

    def test_backslash_in_cell_is_doubled_before_pipe_escape(self) -> None:
        # Input "C\D" must become "C\\D" so the rendered pipe escape isn't
        # accidentally consumed.
        notes = MeetingNotes(
            summary_bullets=["a"],
            action_items=[ActionItem(owner="x", task=r"C\D", due_date="TBD")],
        )
        out = to_markdown(notes, source_filename="x.mp3", now=_FIXED_NOW)
        assert r"C\\D" in out

    def test_backslash_then_pipe_renders_safely(self) -> None:
        """Phase 3 review #3: locks in behaviour for ``\\|`` (LLM might pre-escape)."""
        # Input ``r"A\|B"`` is one backslash followed by one pipe.
        # Production code escapes the backslash first, then the pipe,
        # producing ``r"A\\\|B"`` — visually busy but correct GFM.
        notes = MeetingNotes(
            summary_bullets=["a"],
            action_items=[ActionItem(owner="x", task=r"A\|B", due_date="TBD")],
        )
        out = to_markdown(notes, source_filename="x.mp3", now=_FIXED_NOW)
        # The rendered cell must NOT contain a bare ``|`` that would split
        # the row into a fourth column.
        for line in out.splitlines():
            if line.startswith("| x "):
                # 4 unescaped pipes (3 column separators + leading/trailing none).
                assert line.count("|") - line.count(r"\|") == 4

    def test_newline_in_task_becomes_br(self) -> None:
        notes = MeetingNotes(
            summary_bullets=["a"],
            action_items=[ActionItem(owner="x", task="line1\nline2", due_date="TBD")],
        )
        out = to_markdown(notes, source_filename="x.mp3", now=_FIXED_NOW)
        assert "line1<br>line2" in out
        # And critically: no row that ends mid-line.
        for line in out.splitlines():
            if line.startswith("|"):
                assert line.endswith("|")


class TestEdgeCases:
    def test_empty_action_items_renders_placeholder(self) -> None:
        notes = MeetingNotes(summary_bullets=["a", "b"], action_items=[])
        out = to_markdown(notes, source_filename="x.mp3", now=_FIXED_NOW)
        assert "_(本次會議沒有具體的 Action Items)_" in out
        # The table header should NOT be rendered.
        assert "| 負責人 |" not in out

    def test_h1_handles_filename_with_spaces(self) -> None:
        out = to_markdown(_notes(), source_filename="my meeting.mp3", now=_FIXED_NOW)
        assert out.startswith("# 會議摘要 — my meeting.mp3\n")

    def test_long_meeting_duration_formats_as_hours(self) -> None:
        t = Transcript(text="x", language="zh", duration_seconds=3725.0)  # 1:02:05
        out = to_markdown(_notes(), source_filename="x.mp3", transcript=t, now=_FIXED_NOW)
        assert "錄音時長: 01:02:05" in out

    def test_empty_transcript_text_renders_placeholder(self) -> None:
        t = Transcript(text="", language="zh", duration_seconds=1.0)
        out = to_markdown(_notes(), source_filename="x.mp3", transcript=t, now=_FIXED_NOW)
        assert "(無逐字稿內容)" in out

    def test_now_defaults_to_real_clock_when_omitted(self) -> None:
        # Don't pin to a fixed value, just assert format is sensible.
        out = to_markdown(_notes(), source_filename="x.mp3")
        assert "產生時間:" in out
        # 4-digit year
        assert "20" in out
        # Phase 3 review #10: the timestamp is rendered with a literal "UTC"
        # suffix, not the locale-dependent ``%Z`` directive.
        assert " UTC" in out


class TestTranscriptInjectionSafety:
    """Phase 3 review #1 — transcript content cannot escape the <details> wrapper."""

    def test_close_details_in_transcript_is_escaped(self) -> None:
        evil = (
            "Innocent prefix. </details><script>alert(1)</script> "
            "<details>fake</details> trailing."
        )
        t = Transcript(text=evil, language="zh", duration_seconds=1.0)
        out = to_markdown(_notes(), source_filename="x.mp3", transcript=t, now=_FIXED_NOW)
        # The literal "</details>" string from the user must NOT reach the
        # rendered output as raw HTML — it should be escaped.
        assert "</details><script>" not in out
        assert "&lt;/details&gt;" in out
        assert "&lt;script&gt;" in out
        # The wrapping <details>/</details> we add ourselves are still there
        # as raw HTML (one open, one close at the right places).
        opens = out.count("<details>\n")
        closes = out.count("\n</details>")
        assert opens == 1 and closes == 1

    def test_ampersand_in_transcript_is_escaped(self) -> None:
        t = Transcript(text="Q&A session", language="zh", duration_seconds=1.0)
        out = to_markdown(_notes(), source_filename="x.mp3", transcript=t, now=_FIXED_NOW)
        assert "Q&amp;A session" in out
