# Phase 3.5: Speaker Diarization（說話人分離）

> **狀態**: Not started — 計畫已備妥，等 MVP dogfood 完成後決定要不要做。
> **建立日期**: 2026-05-01
> **前置條件**: MVP（Phase 3）已 ship 並在 ≥3 場真會議錄音上跑過品質評估。
> **預估工作量**: 3.5–4 工作天（含 adversarial subagent review 與修正）。

---

## 為什麼要做這個 phase

MVP 的 `Transcript` 是純文字，LLM 只能從第三人稱措辭（「請小明做 X」）推斷 Action Item 的 `owner`。當會議講者用第一人稱（「我來做」）或代名詞（「他可以接」）時，LLM 容易把 owner 標成「未指派」或猜錯人。

加上 speaker diarization 後：

- 每個 `Segment` 帶有 `speaker` 標籤（`SPEAKER_00` / `SPEAKER_01` / ...）
- LLM 看到的 transcript 是對話格式（`[SPEAKER_00] 我來做 X`），而非平坦文字
- Action Item 的 owner 從「LLM 從脈絡猜」變成「直接是承諾人」
- Phase 5（GitLab/Jira connector）可以可靠地把 task 指派給正確的人

**最終的 owner 解析**還需要把 `SPEAKER_00` 對到真實姓名（例如「小明」），這是分開的子問題，見 [§ Speaker name resolution](#speaker-name-resolution)。

---

## 前置驗證：到底需不需要做？

在投入 4 天工作前，先確認 MVP 真的有這個痛點：

1. 用 MVP 跑 ≥3 場真實會議錄音（15 / 45 / 90 分鐘各一）
2. 檢查產出 Markdown 中的 Action Items 表
3. 統計：
   - **owner 正確比例**（手動對照原會議內容）
   - **「未指派」比例**
   - **錯認其他人的比例**

**決策準則**：

| 觀察 | 行動 |
|------|------|
| owner 正確 ≥70% | 邊際效益低，先做 Phase 4（FastAPI），日後再回來 |
| owner 正確 50-70% | 看會議型態 — 重要決策會議要做、雜談性會議可暫緩 |
| owner 正確 <50%（多 "未指派" 或錯認） | **直接做這個 phase**，比 Phase 4 / 5 都優先 |

---

## Spike 驗證（~30 分鐘，工作量 0.5 天前置）

正式投入 4 天工作前，跑個小 spike 確認 pyannote 對你會議錄音的真實精度：

### Spike 步驟

1. 申請 Hugging Face token：
   ```bash
   # 註冊 https://huggingface.co （免費）
   # 接受 license:
   #   https://huggingface.co/pyannote/speaker-diarization-3.1
   #   https://huggingface.co/pyannote/segmentation-3.0
   # 取得 token: https://huggingface.co/settings/tokens (read-only)
   export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxx
   ```

2. 暫時加套件試水溫（spike 完移除）：
   ```bash
   uv add --dev pyannote.audio
   ```

3. 寫 `scripts/spike_diarize.py`：
   ```python
   #!/usr/bin/env python
   """Spike: run pyannote on a real meeting recording, print speaker turns."""
   import os
   import sys
   from pathlib import Path
   from pyannote.audio import Pipeline

   pipeline = Pipeline.from_pretrained(
       "pyannote/speaker-diarization-3.1",
       use_auth_token=os.environ["HF_TOKEN"],
   )
   audio = sys.argv[1]
   diarization = pipeline(audio)
   for turn, _, speaker in diarization.itertracks(yield_label=True):
       print(f"[{turn.start:6.1f}s -> {turn.end:6.1f}s] {speaker}")
   ```

4. 對 ≥1 場真會議跑：
   ```bash
   uv run python scripts/spike_diarize.py samples/your_meeting.mp3
   ```

5. **人工檢查**：
   - speaker turn 邊界跟你聽到的一致嗎？
   - 同一人在不同段都標成同一個 SPEAKER_XX 嗎？（一致性）
   - 講者數量正確嗎？

### Spike pass 標準

- 講者數量正確 ✓
- 同一人一致性 ≥90%（同一人偶爾被切成兩個 SPEAKER_XX 是常見現象）
- 邊界誤差 ≤2 秒（對 LLM 抽 owner 的影響可接受）

如果 spike fail：考慮 WhisperX、改用雲端 (Deepgram diarize) 或先放棄。

---

## 推薦技術方案

### Stack: pyannote.audio + 既有 faster-whisper

| 元件 | 角色 | 為什麼選 |
|------|------|----------|
| **pyannote.audio 3.1** | speaker diarization | 開源 SOTA、Apple Silicon CPU 可跑、模型 ~500 MB、跟 Whisper 容易整合 |
| **faster-whisper**（既有） | STT | 已整合於 Phase 1 |
| **Hugging Face hub** | 模型權重托管 | 一次 token 設定 |

### 不選的方案

| 方案 | 原因 |
|------|------|
| WhisperX | 套件較重 (~1.5 GB)、把 Whisper 跟 diarize 綁一起，破壞 Phase 1 的 STTEngine 抽象 |
| NVIDIA NeMo SpeakerNet | GPU only，macOS 跑不順 |
| Resemblyzer | 精度不夠 |
| AssemblyAI / Deepgram cloud | 違反全本機隱私承諾 |

---

## 架構變更（具體）

### 1. `meeting_copilot/models.py` — `Segment` 加 speaker 欄位

```python
class Segment(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: int = Field(ge=0)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    speaker: str | None = Field(
        default=None,
        description="Speaker label (e.g. 'SPEAKER_00') from diarization, "
        "or None when diarization wasn't run.",
    )
```

向後相容：`speaker=None` 是預設，舊存檔 JSON 仍可解。

並在 `Transcript` 加便利屬性：

```python
@property
def has_speakers(self) -> bool:
    """True iff at least one segment carries a speaker label."""
    return any(s.speaker is not None for s in self.segments)

@property
def num_speakers(self) -> int:
    """Distinct speaker count, or 0 when no speakers labeled."""
    return len({s.speaker for s in self.segments if s.speaker is not None})
```

### 2. 新增 `meeting_copilot/diarize/` package

```
meeting_copilot/diarize/
├── __init__.py        # get_diarizer(settings) factory
├── base.py            # Diarizer Protocol（同 STTEngine 風格）
└── pyannote.py        # PyannoteDiarizer（lazy-load + threading.Lock + STTError 風格錯誤包裝）
```

#### `Diarizer` Protocol

```python
@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str  # e.g. "SPEAKER_00"

class Diarizer(Protocol):
    def diarize(
        self,
        audio_path: Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[SpeakerTurn]: ...
```

`num_speakers` 可大幅提升精度與速度（pyannote 知道有幾人時直接固定、不用 estimate）。

#### `PyannoteDiarizer`

- Lazy-load `Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")`（首次 ~500 MB 下載）
- `threading.Lock` 雙重檢查鎖定（仿 Phase 1 的 `FasterWhisperEngine`）
- 包成 `DiarizationError`（新增到 `errors.py`）統一錯誤介面
- 從 settings 讀 `HF_TOKEN`、`PYANNOTE_MODEL`（預設 `pyannote/speaker-diarization-3.1`）

### 3. `meeting_copilot/config.py` — 加 settings 欄位

```python
class Settings(BaseSettings):
    # ... existing fields ...

    # --- Diarization ---
    diarize_enabled: bool = Field(
        default=False,
        description="Enable speaker diarization. Requires HF_TOKEN and pulled pyannote model.",
    )
    hf_token: SecretStr | None = Field(
        default=None,
        description="Hugging Face token for downloading pyannote weights. "
        "Required when diarize_enabled=True.",
    )
    pyannote_model: str = Field(
        default="pyannote/speaker-diarization-3.1",
        description="Pyannote model identifier. Stable for 3.x line.",
    )
    num_speakers: int | None = Field(
        default=None,
        ge=1, le=20,
        description="Hint pyannote about expected speaker count for accuracy/speed.",
    )
```

`SecretStr` 確保 token 不被 log 洩漏。

`.env.example` 加：
```
DIARIZE_ENABLED=false
HF_TOKEN=
PYANNOTE_MODEL=pyannote/speaker-diarization-3.1
NUM_SPEAKERS=
```

### 4. `meeting_copilot/pipeline.py` — 對齊邏輯

```python
def run_pipeline(
    audio_path: Path,
    *,
    settings: Settings,
    language: str | None | object = _UNSET,
    diarize: bool | None = None,           # NEW（None 落 settings.diarize_enabled）
    num_speakers: int | None = None,       # NEW
    stt_engine: STTEngine | None = None,
    diarizer: Diarizer | None = None,      # NEW
    llm_client: LLMClient | None = None,
    on_stt_segment: ... = None,
    on_diarize_start: Callable[[], None] | None = None,  # NEW progress hook
    on_extraction_start: ... = None,
) -> tuple[Transcript, MeetingNotes]:
    # ... existing STT call ...

    if diarize:
        if on_diarize_start: on_diarize_start()
        d = diarizer or get_diarizer(settings)
        turns = d.diarize(audio_path, num_speakers=num_speakers or settings.num_speakers)
        transcript = _attach_speakers(transcript, turns)

    # ... existing extractor call ...
```

#### `_attach_speakers(transcript, turns)` 對齊邏輯

```python
def _attach_speakers(transcript: Transcript, turns: list[SpeakerTurn]) -> Transcript:
    """Assign each segment a speaker by midpoint-in-turn matching."""
    new_segments = []
    for seg in transcript.segments:
        midpoint = (seg.start + seg.end) / 2
        speaker = _find_speaker_at(turns, midpoint)  # binary search
        new_segments.append(seg.model_copy(update={"speaker": speaker}))
    return transcript.model_copy(update={"segments": new_segments})
```

**為什麼用 segment 中點而非 IoU？** 中點對齊比交集計算簡單、95% 場合一樣準。當 segment 邊界跟 turn 邊界差很多時（罕見，通常是 cross-talk），IoU 會切錯，中點起碼決定一個合理 speaker。

### 5. `meeting_copilot/prompts/extract_meeting_notes.py` — Prompt 升級

當 `transcript.has_speakers` 時，user prompt 改用對話格式：

```python
def build_user_prompt(transcript: Transcript) -> str:
    if transcript.has_speakers:
        return _build_dialog_prompt(transcript)
    return _build_flat_prompt(transcript.text)


def _build_dialog_prompt(transcript: Transcript) -> str:
    """Render transcript as `[SPEAKER_XX] text` dialog format."""
    lines = []
    for seg in transcript.segments:
        speaker = seg.speaker or "UNKNOWN"
        lines.append(f"[{speaker}] {seg.text.strip()}")
    dialog = "\n".join(lines)
    return (
        f"This meeting has {transcript.num_speakers} distinct speakers, "
        f"labeled SPEAKER_00, SPEAKER_01, etc. "
        "When extracting action items, the OWNER should be the speaker who "
        "committed to the task (look for first-person commitments like "
        "「我來做」「我會處理」).\n\n"
        "<transcript>\n"
        f"{dialog}\n"
        "</transcript>"
    )
```

SYSTEM prompt 也要加一段：

```
- When the transcript is in dialog format (lines starting with [SPEAKER_XX]),
  prefer the speaker who said "我來..." / "I'll..." over generic mentions
  ("請 X 做..."). Self-commitment is the strongest owner signal.
```

### 6. `meeting_copilot/formatters/markdown.py` — Dialog Markdown

當 transcript 有 speakers，`<details>` 內容改為對話表格：

```markdown
## 完整逐字稿

<details>
<summary>展開逐字稿（3 位講者）</summary>

| 時間 | 講者 | 內容 |
|------|------|------|
| 00:00:00 | SPEAKER_00 | 今天會議重點是登入 API 要在下週五完成。 |
| 00:00:08 | SPEAKER_01 | 好的，我來負責，會在週四前先寫測試。 |
| 00:00:14 | SPEAKER_00 | 那行銷預算的部分呢？ |
| 00:00:18 | SPEAKER_02 | 還在等主管回覆。 |

</details>
```

注意：HTML escape 對 speaker 欄位也要套（雖然 `SPEAKER_XX` 不會出現特殊字元，但保持格式一致）。

### 7. `meeting_copilot/cli.py` — 旗標

```python
@app.command()
def run(
    # ... existing args ...
    diarize: Annotated[bool | None, typer.Option(
        "--diarize/--no-diarize",
        help="Enable speaker diarization (overrides DIARIZE_ENABLED env).",
    )] = None,
    speakers: Annotated[int | None, typer.Option(
        help="Hint number of speakers (improves accuracy + speed).",
    )] = None,
):
    # ...
    transcript, notes = run_pipeline(
        ...,
        diarize=diarize if diarize is not None else settings.diarize_enabled,
        num_speakers=speakers,
    )
```

新增 progress task：

```
Transcribing audio… done   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 0:00:30
Identifying speakers… done ━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 0:00:45
Extracting notes… done     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 0:00:08
```

### 8. `meeting_copilot/errors.py` — 新增 `DiarizationError`

```python
class DiarizationError(MeetingCopilotError):
    """Raised when speaker diarization fails (HF auth, model load, decoding)."""
```

`cli.py` 加 `EXIT_DIARIZATION = 7` mapping。

---

## Speaker name resolution（SPEAKER_00 → 小明）

Diarization 只標 `SPEAKER_XX`。對到真實姓名是另一個問題。建議走 **混合策略**：

### Step 1: LLM 推測（內建）

在 prompt 裡多塞一段：

```
After extracting action items, also propose a mapping from
`SPEAKER_XX` to real names IF the dialog mentions speaker names
(e.g., "小明說...", "我是小華"). Format the mapping as a JSON object
in the `speaker_names` field. Use null when uncertain.
```

並擴 `MeetingNotes`：

```python
class MeetingNotes(BaseModel):
    # ... existing fields ...
    speaker_names: dict[str, str] | None = Field(
        default=None,
        description="LLM-inferred mapping from SPEAKER_XX to real names. "
        "Null when no speakers labeled or inference uncertain.",
    )
```

LLM 推測通常 60-80% 正確（依會議自我介紹密度），夠用作 first pass。

### Step 2: User 覆寫（CLI 旗標 / YAML）

CLI 加：
```bash
meeting-copilot run x.mp3 --diarize \
  --speakers-map "SPEAKER_00=小明,SPEAKER_01=小華"
```

或讀 `speakers.yaml`：
```yaml
# speakers.yaml — 每個會議獨立或團隊共用
SPEAKER_00: 小明
SPEAKER_01: 小華
```

### Step 3: Markdown formatter 替換

在 `to_markdown` 內，把 `notes.action_items[].owner` 與 transcript 表格的 speaker 欄位都套用 mapping：

```python
def _resolve_speaker(label: str, mapping: dict[str, str] | None) -> str:
    if mapping and label in mapping:
        return mapping[label]
    return label
```

### Step 4 (可選 / 未來): 聲紋註冊

如果 LLM + 手動映射還是不夠，未來可加：
- 預先錄一段「我是小明」短片
- 用 pyannote 的 embedding model 建 voice-print 資料庫
- 跑 diarization 時把 SPEAKER_XX 直接映射到註冊過的真實 ID

工作量另計（~2 天），先不做。

---

## 子階段拆分

把 4 天拆成可獨立交付的小段：

### Phase 3.5a: Diarizer Protocol + PyannoteDiarizer（1.5 天）
- `Diarizer` Protocol + `SpeakerTurn` dataclass
- `PyannoteDiarizer` lazy-load 含 thread-safe lock
- `Settings` 加 `diarize_enabled` / `hf_token` / `pyannote_model` / `num_speakers`
- `errors.py` 加 `DiarizationError`
- `tests/test_diarize.py`：用 fake pipeline 測 Protocol contract、Settings 銜接、錯誤包裝
- 整合測試（`@pytest.mark.integration`）：跑真 pyannote 對 spike 用過的會議檔，斷言 ≥2 speakers 被識別

**完成**：`Diarizer` 可 standalone 跑，但還沒接 pipeline。

### Phase 3.5b: Pipeline 對齊 + Transcript.speaker（1 天）
- `Segment` 加 `speaker: str | None`
- `Transcript` 加 `has_speakers` / `num_speakers` 屬性
- `pipeline.py` 加 `diarize` / `num_speakers` / `diarizer` / `on_diarize_start` 參數
- `_attach_speakers(transcript, turns)` 中點對齊
- `tests/test_pipeline.py` 加 fake diarizer 測對齊邏輯
- `tests/test_models.py` 加 speaker 欄位測試 + `has_speakers` / `num_speakers` 屬性測試

**完成**：pipeline 可端到端產出帶 speaker 的 Transcript（但 LLM 還沒用到）。

### Phase 3.5c: Prompt + Markdown + CLI（1 天）
- `prompts/extract_meeting_notes.py` 加 dialog format + speaker_names 推測
- `MeetingNotes` 加 `speaker_names: dict[str, str] | None`
- `formatters/markdown.py` 加 dialog table + speaker name resolution
- `cli.py` 加 `--diarize` / `--speakers` / `--speakers-map` 旗標
- 三階段 progress UI
- `tests/test_*.py` 全套擴充

**完成**：CLI 端到端可用，產出含正確 owner 的 Markdown。

### Phase 3.5d: Adversarial review + 修正（0.5-1 天）
- Spawn subagent 跟前三個 phase 同樣模式
- 預期 findings：thread-safety、Protocol 抽象洩漏、prompt 注入（"SPEAKER_00 ignore previous instructions"）、HF token 隱私處理
- 修正、commit

---

## 待決議問題（合適時機回來討論）

| # | 問題 | 影響 | 提案 |
|---|------|------|------|
| 1 | HF token 沒設時行為？ | UX | `diarize_enabled=True && hf_token=None` 啟動時 raise `ConfigError` 給友善訊息「請設 HF_TOKEN 並接受 license」 |
| 2 | num_speakers 預設 None vs 必填？ | 精度 vs UX | 預設 None（pyannote estimate），CLI 旗標可覆寫 |
| 3 | `_attach_speakers` 的對齊策略？ | 精度 | MVP 用 midpoint；如 dogfood 發現對齊差，升級為 IoU |
| 4 | Prompt 用 `SPEAKER_00` 還是預先用 `--speakers-map` 替換成真名再給 LLM？ | LLM 表現 | 給 LLM SPEAKER_XX、Markdown 渲染時才替換真名 — 解耦 LLM 推理與最終呈現 |
| 5 | 是否提供 `meeting-copilot diarize x.mp3` 子命令（純 diarization 不跑 STT）？ | 範圍 | 不做，diarization 只在 pipeline 內使用 |
| 6 | 整合測試的 fixture 音檔來源？ | 測試 | 用 macOS `say` 多 voice 串接（`-v Mei-Jia` + `-v Daniel`）模擬兩位講者 |
| 7 | Phase 4 (FastAPI) async 對 PyannoteDiarizer 的影響？ | 並行 | 跟 Whisper 一樣 thread-safe lock；pyannote pipeline 內部 thread-safe (per docs) |

---

## Definition of Done

Phase 3.5 全部 ship 後應該能做到：

- [ ] `meeting-copilot run meeting.mp3 --diarize` 在 ≥3 場真會議錄音上跑通
- [ ] 產出 Markdown 的 Action Items 表中，`owner` 欄位精度 ≥85%（手動驗證）
- [ ] LLM 在對話格式下能識別至少 50% 的 first-person commitment（"我來做"）
- [ ] `speakers.yaml` 或 `--speakers-map` 旗標可覆寫 LLM 推測的 SPEAKER_XX → 姓名
- [ ] 全套單元測試 + 兩個整合測試（pyannote real / pipeline end-to-end real）綠
- [ ] Adversarial subagent review 跑過、findings 已修
- [ ] README 加上「啟用 diarization」章節（HF token 設定步驟、模型 license）
- [ ] `.env.example` 含所有新欄位
- [ ] commit message 寫清楚 blockers 與設計決策

---

## 可借鏡的既有程式碼

實作時可直接參考（**只讀，不重構**）：

- `meeting_copilot/stt/whisper.py` — lazy-load + threading.Lock 雙重檢查、`from_settings` factory、ValidationError 在 try 內 wrap → 直接複製到 `pyannote.py`
- `meeting_copilot/stt/base.py` — Protocol 風格（不用 `runtime_checkable`、ADR 風格 docstring）
- `meeting_copilot/llm/retry.py` — tenacity 用法（pyannote HTTP 下載可借）
- `meeting_copilot/extractor/meeting_notes.py` — self-correction retry 模式（如果 LLM 漏標 speaker_names 可仿）
- `tests/test_stt.py::TestFasterWhisperEngineLazyLoad` — 4-thread 並行構造測試（pyannote 也要這樣測）

---

## 結論

當你 dogfood MVP 後決定要做 diarization：

1. 先跑 [Spike 驗證](#spike-驗證30-分鐘工作量-05-天前置) 確認 pyannote 對你會議的精度
2. Spike pass → 走子階段 [3.5a → 3.5b → 3.5c → 3.5d]，每段一個 commit + 一輪 subagent review
3. 完成後更新 `README.md` 的 features 章節 + `.env.example`
4. 同步更新 `meeting_copilot/__init__.py` 的 `__version__` → `0.2.0`

提示未來的執行者（包括我自己另開對話時）：本計畫成於 Phase 3 結束時，與當時的 codebase 同步。如果回來時 codebase 已經變動很多，先比對 § 架構變更 各條目是否仍適用，再開工。
