# Meeting Copilot

本機優先的會議錄音 → 自動筆記流水線。餵入 `.mp3`（或其他常見音訊格式），自動產出含「重點摘要」與「Action Items」的 Markdown 筆記。

**隱私設計**：音訊與逐字稿完全不離開你的機器。STT 用 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)，LLM 用本機 [Ollama](https://ollama.com)。

## 系統需求

- macOS（Apple Silicon 推薦）或 Linux
- Python 3.11 / 3.12
- [uv](https://docs.astral.sh/uv/) 套件管理工具
- ffmpeg（音訊解碼）
- Ollama（本機 LLM 推論）

### 硬體與模型對應

| 機器 | 推薦 LLM 模型 | RAM 需求 |
|------|---------------|----------|
| M1 / M2 8 GB | `qwen2.5:7b-instruct` | ~6 GB |
| M2 / M3 16 GB（**最常見**） | `qwen2.5:14b-instruct` ← 預設 | ~10-12 GB |
| M3 Pro / Max 32 GB+ | `qwen2.5:32b-instruct` | ~22 GB |

STT 預設使用 `large-v3-turbo`（809M 參數，速度與品質的最佳平衡）；8 GB 機器可降為 `medium`。

## 安裝

```bash
# 1. 系統相依
brew install ffmpeg ollama

# 2. 啟動 Ollama 並拉取模型（依機器選擇大小）
ollama serve &
ollama pull qwen2.5:14b-instruct

# 3. 安裝 Python 相依
cd /path/to/meeting_copilot
uv sync

# 4. 複製設定檔
cp .env.example .env
# 視需要編輯 .env 調整模型大小
```

## 使用（MVP，待 Phase 3 完成）

```bash
uv run meeting-copilot run input.mp3 -o notes.md
```

目前處於 Phase 0（鷹架階段），尚無可執行的 CLI 指令。請見 `/Users/vince.huang/.claude/plans/1-the-expressive-coral.md` 了解整體開發路線圖。

## 開發

```bash
make install     # uv sync（含 dev 群組）
make test        # 跑單元測試（不含 integration）
make lint        # ruff check
make format      # ruff format
make typecheck   # mypy
```

跑真 Whisper / Ollama 的整合測試：

```bash
uv run pytest -m integration
```

## 專案結構

```
meeting_copilot/
├── config.py          # 設定（pydantic-settings）
├── errors.py          # 自訂例外
├── logging.py         # rich handler
├── models.py          # Pydantic schemas（Phase 1+）
├── stt/               # faster-whisper（Phase 1）
├── llm/               # Ollama client（Phase 2）
├── prompts/           # SYSTEM / USER 模板（Phase 2）
├── extractor/         # LLM 抽取邏輯（Phase 2）
├── formatters/        # Markdown 輸出（Phase 3）
├── pipeline.py        # 端到端編排（Phase 3）
└── cli.py             # typer app（Phase 3）
docs/plans/            # 已備妥但未開工的 phase 計畫 + roadmap
├── roadmap.md         # 整體狀態 + Phase 4/5/6 todo + 跨 phase 優化 + 設計決策快速參考
└── speaker-diarization.md  # Phase 3.5 — 說話人分離（dogfood 後決定要不要做）
```

## 後續路線圖

完整 todo 清單、跨 phase 優化、模型升級路徑、guardrails 都在 [`docs/plans/roadmap.md`](docs/plans/roadmap.md)。下表是高階摘要：

| Phase | 狀態 | 說明 |
|-------|------|------|
| 0 | ✅ Shipped | 鷹架 |
| 1 | ✅ Shipped | STT（faster-whisper） |
| 2 | ✅ Shipped | LLM 抽取（Ollama） |
| 3 | ✅ Shipped | CLI + Markdown — **MVP** |
| 3.5 | 📋 Planned | [Speaker Diarization](docs/plans/speaker-diarization.md) — 識別誰在講話，提升 Action Item owner 精度 |
| 4 | 📋 Planned | [FastAPI receiver](docs/plans/roadmap.md#phase-4--fastapi-receiver) |
| 5 | 📋 Planned | [GitLab/Jira connector](docs/plans/roadmap.md#phase-5--gitlab--jira-connector) |
| 6 | 📋 Planned | [Slack/Teams bot](docs/plans/roadmap.md#phase-6--slack--teams-bot) |
