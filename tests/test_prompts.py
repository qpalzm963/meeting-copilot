"""Tests for :mod:`meeting_copilot.prompts.extract_meeting_notes`.

The prompt is itself a small piece of software with two contracts:

1. **Mechanical**: ``build_system_prompt(schema)`` interpolates the schema
   and a few-shot example without breaking JSON structure or producing
   invalid Python f-string output.
2. **Behavioural**: the embedded few-shot example must itself be a valid
   :class:`~meeting_copilot.models.MeetingNotes` payload — otherwise we'd
   be teaching the model to produce schema-violating output.
"""

from __future__ import annotations

import json

from meeting_copilot.models import MeetingNotes
from meeting_copilot.prompts.extract_meeting_notes import (
    _EXAMPLE_OUTPUT,
    build_correction_user_prompt,
    build_system_prompt,
    build_user_prompt,
)


class TestSystemPrompt:
    def test_embeds_schema(self) -> None:
        schema = MeetingNotes.model_json_schema()
        prompt = build_system_prompt(schema)
        # Schema's top-level "properties" key must appear in the rendered prompt.
        assert "summary_bullets" in prompt
        assert "action_items" in prompt
        assert "due_date" in prompt

    def test_embeds_example(self) -> None:
        schema = MeetingNotes.model_json_schema()
        prompt = build_system_prompt(schema)
        # The example uses 小明 — the rendered prompt should contain it.
        assert "小明" in prompt
        assert "登入 API" in prompt

    def test_includes_honesty_rules(self) -> None:
        # The "do not fabricate" instruction is the single most important
        # behavioural guardrail; lock it in so future prompt edits don't drop it.
        prompt = build_system_prompt(MeetingNotes.model_json_schema())
        assert "fabricate" in prompt.lower() or "fabricate" in prompt
        assert "未指派" in prompt
        assert "TBD" in prompt

    def test_chinese_instruction_about_traditional_characters(self) -> None:
        prompt = build_system_prompt(MeetingNotes.model_json_schema())
        assert "繁體中文" in prompt or "Traditional Chinese" in prompt


class TestExampleIsItselfValid:
    """The few-shot example MUST satisfy MeetingNotes — otherwise we teach the
    model to violate the schema."""

    def test_example_is_valid_meeting_notes(self) -> None:
        notes = MeetingNotes.model_validate(_EXAMPLE_OUTPUT)
        assert 3 <= len(notes.summary_bullets) <= 7
        assert all(item.owner and item.task for item in notes.action_items)


class TestUserPrompt:
    def test_includes_transcript_text(self) -> None:
        prompt = build_user_prompt("今天會議重點。請小明完成 API。")
        assert "今天會議重點" in prompt
        assert "小明" in prompt

    def test_uses_xml_style_tags(self) -> None:
        # XML-style tags help models recognise document boundaries; the
        # extractor's correction prompt also uses them, so consistency matters.
        prompt = build_user_prompt("test")
        assert "<transcript>" in prompt
        assert "</transcript>" in prompt

    def test_strips_whitespace(self) -> None:
        prompt = build_user_prompt("  hello  \n\n  ")
        # The transcript body inside the tags should be trimmed.
        assert "<transcript>\nhello\n</transcript>" in prompt


class TestCorrectionPrompt:
    def test_includes_all_three_blocks(self) -> None:
        prompt = build_correction_user_prompt(
            transcript_text="hi",
            previous_output='{"foo": "bar"}',
            validation_error="summary_bullets is required",
        )
        assert "<transcript>" in prompt
        assert "<previous_response>" in prompt
        assert "<validation_error>" in prompt
        assert "summary_bullets is required" in prompt

    def test_previous_output_preserved_verbatim(self) -> None:
        previous = json.dumps({"summary_bullets": []}, indent=2, ensure_ascii=False)
        prompt = build_correction_user_prompt(
            transcript_text="hi",
            previous_output=previous,
            validation_error="too short",
        )
        assert previous in prompt
