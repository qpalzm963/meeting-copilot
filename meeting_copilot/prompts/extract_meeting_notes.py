"""Prompt construction for the meeting-notes extraction task.

Why English instructions for a Mandarin-output task?
    Empirically, instruction-tuned models (Qwen 2.5, Llama 3, Claude) follow
    English system instructions more reliably than Chinese ones, even when
    asked to *produce* Chinese output. The system prompt is therefore in
    English; the few-shot example shows Chinese values inside the JSON
    object so the model learns to emit Chinese where it matters.

Why a few-shot example?
    Local 14B models like Qwen 2.5 occasionally drift from a strict schema
    when given only a description. A single concrete example anchors the
    output shape and substantially reduces validation-retry rate (the cost
    of a few hundred tokens is much less than the cost of a second LLM call).

The schema is also embedded in the prompt as a JSON block — redundant for
providers with native structured output (Anthropic tool-use, OpenAI
``json_schema`` strict mode), but essential for Ollama where ``json_object``
mode only enforces "is JSON", not "matches schema".
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

# We deliberately do NOT include today's date in the prompt: Phase 2 keeps the
# LLM stateless on time. Phase 3+ may inject a "today is YYYY-MM-DD" block to
# resolve relative dates like "下週五" into ISO dates; until then, the prompt
# instructs the model to leave such phrases verbatim or use "TBD".

_SYSTEM_INSTRUCTIONS = """\
You are a meticulous bilingual meeting secretary. Read the meeting transcript provided by the user and extract structured notes.

# Extraction rules

1. Produce a JSON object that conforms to the schema given below — no other text, no markdown fences, no commentary.
2. The JSON KEYS are English (e.g. `summary_bullets`, `action_items`, `owner`).
3. The JSON STRING VALUES must be in 繁體中文 (Traditional Chinese). Use 繁體 characters, not 簡體.
4. `summary_bullets`:
   - Aim for around 5 bullets. 1 minimum, 7 maximum.
   - **Prefer fewer bullets over inventing content.** If the meeting only had two real topics, output two bullets.
   - Each bullet is a single sentence capturing one key decision or topic.
5. `action_items`: one entry per concrete TODO discussed.
   - `owner`: the person assigned. Use the exact name from the transcript. If no person is named, use the literal string "未指派".
   - `task`: a concise 繁體中文 description of what needs to happen.
   - `due_date`:
     - If the speaker said a specific date (e.g. "2026-05-15"), use ISO 8601 format `YYYY-MM-DD`.
     - If the speaker used relative timing (e.g. "下週五", "下個月底"), keep that 繁體中文 phrase verbatim.
     - If no deadline was mentioned at all, use the literal string "TBD".
6. `language`: always `"zh-Hant"`.

# Honesty rules — do NOT violate

- NEVER fabricate names, dates, or action items that don't appear in the transcript.
- NEVER summarise content that wasn't said.
- If the transcript is too short or unclear to extract 3 bullets, repeat what was said as best you can; do not invent additional content.

# Schema

```json
{schema}
```

# Example

Example input transcript:
```
今天的會議重點。第一，下週五前完成登入 API，請小明負責。第二，行銷預算還在等主管回覆。第三，下個月開始做整合測試，由整個團隊執行。
```

Example output JSON:
```json
{example}
```
"""

# A canned example that itself satisfies MeetingNotes (3 ≤ bullets ≤ 7,
# valid ActionItem entries). Keep this in sync with the model when the
# schema evolves; tests/test_prompts.py validates it at test time.
_EXAMPLE_OUTPUT: dict[str, Any] = {
    "summary_bullets": [
        "下週五前要完成登入 API，由小明負責主導",
        "行銷預算還在等主管核准後才能執行",
        "下個月開始進行整合測試，全團隊參與",
        "預計兩週內完成完整的 QA 流程",
        "下次會議時間訂於下週三下午兩點",
    ],
    "action_items": [
        {"owner": "小明", "task": "完成登入 API", "due_date": "下週五前"},
        {"owner": "未指派", "task": "等待主管回覆行銷預算", "due_date": "TBD"},
        {"owner": "未指派", "task": "啟動整合測試", "due_date": "下個月"},
    ],
    "language": "zh-Hant",
}


def build_system_prompt(schema: dict[str, Any]) -> str:
    """Build the SYSTEM prompt with the JSON schema embedded.

    :param schema: The output schema, typically
        ``MeetingNotes.model_json_schema()``. Embedded into the prompt so
        the model has it for reference even when the LLM provider doesn't
        enforce schema natively (Ollama).

    The result is cached on the schema's :func:`json.dumps` representation
    — :func:`MeetingNotes.model_json_schema` returns a fresh dict each call
    but its content is stable, so we hash the rendered JSON. Saves Phase 4
    (concurrent FastAPI requests) from re-rendering the same kilobytes of
    text per call.
    """
    return _build_system_prompt_cached(
        json.dumps(schema, indent=2, ensure_ascii=False, sort_keys=True)
    )


@lru_cache(maxsize=4)
def _build_system_prompt_cached(schema_json: str) -> str:
    """Internal cache key is the rendered schema JSON (small, stable, hashable)."""
    return _SYSTEM_INSTRUCTIONS.format(
        schema=schema_json,
        example=json.dumps(_EXAMPLE_OUTPUT, indent=2, ensure_ascii=False),
    )


def build_user_prompt(transcript_text: str) -> str:
    """Build the USER message — the transcript wrapped with a brief framing line.

    Kept dead-simple so a future caller can substitute a different framing
    (e.g. a chunk-of-N message for long meetings) without touching the
    SYSTEM prompt or the schema.
    """
    return (
        "Here is the meeting transcript. "
        "Produce the JSON object as specified by the schema and example.\n\n"
        "<transcript>\n"
        f"{transcript_text.strip()}\n"
        "</transcript>"
    )


def build_correction_user_prompt(
    transcript_text: str,
    previous_output: str,
    validation_error: str,
) -> str:
    """Build a follow-up USER prompt asking the model to fix a validation error.

    Used by :mod:`meeting_copilot.extractor.meeting_notes` after the first
    attempt's output failed Pydantic validation. The model sees its own
    previous bad output along with the precise error message.
    """
    return (
        "Your previous response failed schema validation. "
        "Re-emit the JSON object, fixing the validation error described below.\n\n"
        "<transcript>\n"
        f"{transcript_text.strip()}\n"
        "</transcript>\n\n"
        "<previous_response>\n"
        f"{previous_output}\n"
        "</previous_response>\n\n"
        "<validation_error>\n"
        f"{validation_error}\n"
        "</validation_error>\n\n"
        "Output only the corrected JSON object, no commentary."
    )
