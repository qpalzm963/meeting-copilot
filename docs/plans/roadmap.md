# Roadmap & 優化 Todos

> **目的**：統一 list 已 ship / 已規劃 / 待優化的工作項目。每一項夠 actionable，未來任意 session 開啟即可挑一條動工。
> **建立日期**：2026-05-01（MVP 完成當日）
> **格式**：Phase 4-6 用 todo checklist；跨 phase 優化獨立成區；設計決策只保留 cross-phase 還用得到的條目。

---

## Phase 狀態

| Phase | 狀態 | 簡述 | 詳細計畫 / 出處 |
|-------|------|------|----------------|
| 0 | ✅ Shipped | 鷹架（uv + pyproject + Makefile + ruff/mypy/pytest） | commit `ed62103` |
| 1 | ✅ Shipped | STT 模組（faster-whisper + STTEngine Protocol） | commit `042a0e5` |
| 2 | ✅ Shipped | LLM 抽取器（Ollama via openai SDK + self-correction retry） | commit `e8fb2be` |
| 3 | ✅ Shipped | CLI + Markdown formatter — **MVP** | commit `fe564bb` |
| 3.5 | 📋 Planned | Speaker Diarization（pyannote） | [`speaker-diarization.md`](./speaker-diarization.md) |
| 4 | 📋 Planned | FastAPI Receiver | [§ Phase 4 below](#phase-4--fastapi-receiver) |
| 5 | 📋 Planned | GitLab / Jira Connector | [§ Phase 5 below](#phase-5--gitlab--jira-connector) |
| 6 | 📋 Planned | Slack / Teams Bot | [§ Phase 6 below](#phase-6--slack--teams-bot) |
| UI | 📋 Planned | 前台 UI（待 plan） | （規劃中） |

---

## Phase 4 — FastAPI Receiver

**目標**：HTTP API 接收音檔上傳，非同步產出筆記。CLI / future Bot / future UI 都可以呼叫同一組 endpoint。

**預估**：2 工作天 + 0.5 天 adversarial subagent review。

### 工作項目

- [ ] `meeting_copilot/api/main.py`: `POST /v1/transcripts`（multipart 上傳，回 `202 Accepted` + job id）
- [ ] `meeting_copilot/api/main.py`: `GET /v1/transcripts/{id}`（回 status + 完成時的 `MeetingNotes` JSON）
- [ ] `meeting_copilot/api/schemas.py`: 請求/回應 Pydantic 模型 — **與 `meeting_copilot/models.py` 解耦**，wire format 可獨立演進
- [ ] Job 佇列：先用 `asyncio.create_task` + 記憶體 dict（單機單使用者夠用）；docstring 註明升級到 RQ/Redis 的時機與遷移路徑
- [ ] 儲存：`./data/jobs/{id}/{transcript.json,notes.json,notes.md}`（純檔案系統 + JSON 序列化，沿用 MVP guardrail「Phase 0-3 不加資料庫」）
- [ ] 認證：`API_TOKEN` 環境變數，bearer token；缺/錯回 401
- [ ] 用 `asyncio.to_thread(run_pipeline, ...)` 把 sync pipeline 包到 worker thread（呼應 `llm/base.py` ADR-1）
- [ ] 端到端整合測試：`httpx.AsyncClient` + `pytest-asyncio`
- [ ] **Adversarial subagent review** 預期重點：
  - async 對 sync `run_pipeline` 的 thread pool 行為（會不會把 event loop block 住）
  - job race condition（同一 id 並發更新）
  - bearer token 永久有效，沒有 rotation
  - 儲存路徑 traversal 安全（`{id}` 必須驗證為合法 UUID）
  - upload 大小上限與磁碟用量
- [ ] 撰寫 `docs/plans/` 內 phase 4 的詳細計畫前先 dogfood MVP，避免規劃過度

### 已備好的 hook 點（MVP 已做）

- `pipeline.run_pipeline` 已支援 `language` kwarg、可注入 `stt_engine` / `llm_client`，Phase 4 直接餵 per-request 的 language
- `formatters.to_markdown` 是 pure sync function，FastAPI handler 可直接呼叫
- `errors.py` 已有完整 hierarchy；handler 把 domain exception 對應到 HTTP status
- `Transcript` / `MeetingNotes` 都 frozen + 有 forward-compat optional fields，存成 JSON 後可平滑升 schema

---

## Phase 5 — GitLab / Jira Connector

**目標**：把 `MeetingNotes.action_items` 自動開為 GitLab / Jira issue。

**預估**：2 工作天 + 0.5 天 review。**前置**：Phase 4 完成（API endpoint 才有地方掛）。

### 工作項目

- [ ] `meeting_copilot/connectors/base.py`: `IssueConnector` Protocol（仿 `STTEngine` / `LLMClient` 風格 — 不用 `runtime_checkable`、`from_settings` factory）
- [ ] `meeting_copilot/connectors/gitlab.py`：用 `python-gitlab` 套件
- [ ] `meeting_copilot/connectors/jira.py`：用 `jira` 套件
- [ ] **依賴隔離**：兩個套件僅在此 phase 才加入 `pyproject.toml`，避免膨脹 MVP 的 install footprint
- [ ] 負責人對應：`owners.yaml`，格式 `{ "張小明": "zhangxiaoming@company.com" }`；查不到則 unassigned 並 log warning
- [ ] **冪等性**：把建立的 issue URL 回寫到 job 的 JSON（`data/jobs/{id}/issues.json`），重跑為 no-op；`--force` 旗標可覆寫
- [ ] CLI 旗標 `--create-issues {gitlab,jira,none}`
- [ ] API endpoint `POST /v1/transcripts/{id}/issues`（依 Phase 4）
- [ ] 用 `respx` mock 兩家 API 寫測試（`tests/test_connectors.py`）
- [ ] 整合測試 `@pytest.mark.integration` — 對真 GitLab / Jira 跑一個小 issue，確認 round-trip
- [ ] **Adversarial subagent review** 預期重點：
  - 因 `due_date` 是 free string（ISO / 中文 / TBD），需要用 `parsed_due_date` property（已在 Phase 2 review #8 補上）
  - GitLab API rate limit 處理（複用 tenacity）
  - 大量 action items 時 batch vs 單筆建立的 trade-off
  - 真實 owner 名字含特殊字元（如 `'O'Brien`）的 escaping

### 已備好的 hook 點

- `ActionItem.parsed_due_date: date | None` 屬性可直接餵 GitLab `due_date` 欄位
- `MeetingNotes.action_items` 是 `list[ActionItem]`，遍歷即可

---

## Phase 6 — Slack / Teams Bot

**目標**：在頻道丟音檔 → bot 自動回貼會議筆記。零摩擦的非技術同仁入口。

**預估**：Slack 2 工作天 / Teams 3 工作天 + 各 0.5 天 review。**前置**：Phase 4（呼叫 HTTP API）+ Phase 5（自動開 issue）擇優 — Slack 可先不依 Phase 5。

### Slack 工作項目

- [ ] `meeting_copilot/bots/slack.py`：Slack Bolt for Python
- [ ] 監聽 `file_shared` event；判斷副檔名為支援的音訊格式
- [ ] 下載音檔 → 呼叫 `pipeline.run_pipeline`（直接 import 比走 HTTP API 簡單；後者 Phase 4 才有）
- [ ] 回貼 Markdown 摘要到原 thread；完整 transcript 上傳為 file attachment
- [ ] 環境變數 `SLACK_BOT_TOKEN` / `SLACK_SIGNING_SECRET`
- [ ] 獨立進程：`python -m meeting_copilot.bots.slack`（與 FastAPI 解耦）
- [ ] **adversarial review** 預期重點：Slack file API 的暫存 URL 過期、event re-delivery 冪等性、頻道權限、bot mention 觸發 vs 自動處理所有檔案的政策

### Teams 工作項目

- [ ] `meeting_copilot/bots/teams.py`：Microsoft Bot Framework SDK
- [ ] **延後做**：Slack 先 ship 並驗證價值；Teams 設定步驟非常痛（Azure AD / App Studio / 多次 manifest 校驗）

### Guardrail

❌ **Slack 之前不做 Teams** — 別倒序執行。

---

## 跨 phase 優化 todos

從 MVP 過程中的 D1-D5 設計決策、guardrails、reviews 萃取出的「未來會用到但 MVP 不做」項目：

- [ ] **雲端 LLM fallback**：MVP 不做。觸發條件：Ollama 14B 後續品質不夠、且 32B 仍不夠 → 啟用。`LLMClient` Protocol 已抽象（`meeting_copilot/llm/base.py` 有 ADR-2 註解），新增 `llm/anthropic_client.py` 或 `llm/openai_client.py` 一檔 + 修改 `llm/__init__.py` factory 一個 branch 即可
  - Anthropic：用 tool-use 強制 schema（`tool_choice={"type":"tool","name":"extract"}`）
  - OpenAI：用 `response_format={"type":"json_schema",...,"strict":true}`，注意 strict 模式要求所有 field `required` 且 `additionalProperties:false`
- [ ] **Chunked extraction**：MVP 不切片，因 90 分鐘以內會議在 Qwen 2.5 14B 的 32K context 內綽綽有餘。觸發條件：transcript 超過 25K tokens（約 2.5 小時 +）→ 在 `meeting_copilot/extractor/` 加 `chunked_extract.py`
  - 切片策略：依 `Transcript.segments` 的時間軸切成 20-30 分鐘片段
  - 各片段獨立抽 Action Items，最後合併並用 LLM 去重 / 跨片段彙整
  - 摘要 bullets 對長會議特別需要這層彙整（單片段 5 點 × 4 片段 = 20 點，太多）
- [ ] **容器化**：未來 docker-compose 可參考 `~/develop/project/game_server/docker-compose.yml` 模板。注意 GPU passthrough（如要跑 cuda）
- [ ] **資料庫持久化**：Phase 4 預設用檔案系統 + JSON。需要「列出所有 jobs」、「跨使用者隔離」時才升 SQLite，再升 Postgres
- [ ] **Markdown formatter 多模板**：目前固定中文標題。Phase 6 Slack 可能需要 Slack mrkdwn 格式（不同的 bold/list 語法），抽 `formatters/slack_blocks.py`
- [ ] **進度 callback 升級**：`pipeline.run_pipeline` 目前 `on_stt_segment` / `on_extraction_start` 是 sync callback。Phase 4 async 改用 `asyncio.Queue` 推 progress 事件給 SSE / WebSocket
- [ ] **TranscriptRedactingFilter** 範圍擴大：目前只 redact `Transcript` / `Segment` / `MeetingNotes` 三類 Pydantic 物件。如未來新增 `ActionItem` 個別 log（不 wrap 在 MeetingNotes 內）也要加進去
- [ ] **Diarization (Phase 3.5)** 完整計畫已備妥：[`speaker-diarization.md`](./speaker-diarization.md)。可以與 Phase 4 平行進行（彼此獨立）

---

## 關鍵設計決策（D1-D5，跨 phase 沿用）

精簡版逐條，未來 phase 實作時請延續：

- **D1 結構化輸出策略**（`prompts/extract_meeting_notes.py` 與 `extractor/meeting_notes.py`）
  - JSON mode + schema embedded in prompt + few-shot example + Pydantic 二次驗證 + 自我修正一次重試 + 降級指引
- **D2 Prompt 語言**：SYSTEM 用英文（Qwen 對英文系統指令遵從度更高），值用繁中。未來雲端 LLM 可放寬此限
- **D3 Token 預算**：Qwen 2.5 14B 32K context 對 90 分鐘會議綽綽有餘；超過 25K 才切片（見上方 chunked extraction 條目）
- **D4 錯誤處理**：每類錯誤對應一個 CLI exit code
  - `STTError` = 2
  - `LLMError` = 3
  - `ExtractionError` = 4
  - `ConfigError` = 5
  - `ProviderNotImplementedError` = 6
  - 預留 `DiarizationError` = 7（Phase 3.5）
  - Phase 4+ 對應 HTTP status：`ConfigError` → 500、其他 domain errors → 502 / 503 / 422 視語意
- **D5 隱私**（一以貫之，不要破例）
  - 全本機處理 — `.env` gitignored、`samples/` gitignored、`data/` 預期 gitignored
  - `TranscriptRedactingFilter` 攔 logger（`meeting_copilot/logging.py`）
  - README 明確標示「本工具預設無任何外部 API 呼叫」
  - 未來啟用雲端 LLM fallback 時要在 CLI 啟動 banner 與 `--help` 明確提示

---

## Guardrails（不要做的事）

仍對未來 phase 適用的紅線：

- ❌ 不自寫 retry — 用 `tenacity`（`meeting_copilot/llm/retry.py` 是參考實作）
- ❌ 不對音訊正規化 — Whisper 自處理 `.mp3 / .wav / .m4a / .flac / .ogg / .webm`
- ❌ 不切片 LLM prompt — 90 分鐘以內 context 夠（見 D3）
- ❌ 不自己包 Ollama HTTP client — 用 `openai` SDK 指向 `http://localhost:11434/v1` 即可
- ❌ Phase 4 不蓋 web UI — JSON API + Markdown 檔就是 UI（除非另起 UI phase 明確規劃）
- ❌ Slack 之前不做 Teams（見 Phase 6）
- ❌ Protocol 不用 `runtime_checkable` — false sense of security，靠 mypy 靜態檢查

---

## 模型建議快速參考

詳細表格在 [README.md](../../README.md) 已有；roadmap 內保留升級路徑：

| 角色 | 預設 | 8GB Mac | 32GB+ Mac | 雲端 fallback |
|------|------|---------|-----------|--------------|
| STT | `large-v3-turbo` | `medium` | `large-v3` | （無，STT 全本機） |
| LLM | `qwen2.5:14b-instruct` | `qwen2.5:7b-instruct` | `qwen2.5:32b-instruct` | Anthropic Sonnet 4.5 / OpenAI gpt-4o |

**升級 trigger**：Action Items 的 `owner` 精度（手動評估）
- ≥85%：保持當前模型
- 70-85%：升一檔（7B → 14B → 32B）
- <70%：考慮 diarization（Phase 3.5）或雲端 fallback

---

## 驗證方式（沿用至 Phase 4+）

每個 phase 完成都跑同一套：

1. **Smoke test**：`make smoke` → 用 `scripts/synth_audio.py` 產出 30-40 秒中文合成音檔 → 跑端到端 pipeline → 檢查產出 Markdown 含必要區段
2. **單元測試**：`uv run pytest`（預設不跑 integration，全部用 Fake 元件）
3. **整合測試**：`uv run pytest -m integration`（CI 環境若無 Ollama / Whisper / Pyannote 則 skip）
4. **人工品質閘**（每個 phase 結束的 dogfood 步驟）：
   - 拿 ≥3 場真實會議跑端到端
   - 統計 Action Item 的 owner 正確率、due_date TBD vs 具體日期比例、bullets 涵蓋度
   - 跟前一個 phase 比有無回歸
5. **Adversarial subagent review**：每個 phase 完成都 spawn 一輪 — Phase 1/2/3 平均 14-17 findings 一輪，是廉價的額外保護層

---

## 給未來執行者的提示

如果你（包括我自己另開 session）走進這份 roadmap：

1. **先看 git log** 確認 Phase 0-3 是否已 ship — `git log --oneline` 應該看到 `ed62103` / `042a0e5` / `e8fb2be` / `fe564bb`
2. **挑一個 phase**：依需求或順序（Phase 4 通常最先，Phase 5 / 6 看使用情境）
3. **進 plan mode 寫該 phase 的詳細計畫**（roadmap 只是 outline）
4. **逐個 todo 實作 + 跑 subagent review + commit**
5. **更新本 roadmap**：把該 phase 從 📋 Planned 改成 ✅ Shipped，加上 commit hash

如果 codebase 變動很大跟這 roadmap 對不上：先比對「跨 phase 優化 todos」與「設計決策 D1-D5」哪些已經失效，再開工。
