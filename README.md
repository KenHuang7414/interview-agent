# 面試練習 Agent

給研究所推甄口試用的互動練習工具（Streamlit）。你上傳成績單、備審資料等文件，它依「面試風格設定檔」出題、評分，並在結束後整理題型分配、引用統計與每題回饋。

## 設計原則

- **程式決定流程，LLM 只負責寫字**：題型、題數分配、錨點（題目要問哪個主題或段落）、要不要追問、API 用幾次，全部由程式依規則決定；LLM 只把題目寫出來、替回答打分，或從文件中抽取資料。
- **LLM 的輸出要被程式檢查**：題目引用的段落編號必須真的在檢索結果裡，否則降級成一般題；評分必須是 1 到 5 的整數。
- **畫面上的統計要誠實**：預定與實際題型分配並排顯示，降級、跳過、不計入平均的項目都會標示。
- **資料盡量留在記憶體**：上傳的內容不寫硬碟；紀錄檔只放長度、次數與代碼，不放內容。

## 功能

- **面試風格設定檔**：`profiles/*.json` 描述學校風格（題型比重、面試官口吻、題庫）。內建 `ncu_demo`、`ntust_demo`、`generic_balanced` 與可自行填寫的 `custom`。示範設定檔只依公開資訊做粗略描述，檔內有免責聲明與來源，不代表任何學校的真實面試。
- **題型規劃器**：六種題型（備審資料、研究計畫、指導教授契合度、專業知識、解題方式、一般題）。依比重用「最大餘數法」分配題數，可固定亂數種子重現同一場的題型順序；資料不足的題型會自動改成一般題，並說明原因。
- **欄位式上傳**：成績單、書審資料、研究計畫、讀書計畫四個欄位，支援 txt、md、pdf，也可以貼上文字。每種題型只從對應欄位的段落檢索。
- **成績單科目抽取**：成績單 PDF（含掃描檔）交給 Claude 直接讀取，抽出科目後以高／中／低標出與目標系所的相關度；你在表格裡確認要納入的科目，「專業知識」題只從已納入的課程出。
- **模擬模式**：開啟時，答完一題只顯示「已收到」，評分、理由與題型要到結果頁才看得到，更接近真實口試。
- **自我介紹開場**：固定第一題，不計入題數與整體平均，並依字數估計講完要多久（語速可校準）。
- **語音作答**：用瀏覽器錄音，在本機以 [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 轉成文字，確認並可修改後才送出。音訊不存檔、不送到任何 API。自我介紹會顯示實際錄音秒數與實際語速。
- **評分與追問**：以具體程度、切題程度、條理三項評分（總分由程式算）；平均低於門檻且設定檔允許時，由程式觸發最多一次追問。
- **結果頁**：預定 vs 實際題型分配、整體平均、備審類題目引用錨點段落的比例、每題回饋與作答方式（打字或語音），可下載 Markdown 與 JSON 紀錄。
- **程式決策紀錄**（側邊欄）：即時列出程式做的每個決定、API 呼叫次數與 token 用量。

## 快速開始

需要 Python 3.12 與 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
```

在專案根目錄建立 `.env`，填入你的 Anthropic API key（`.env` 已在 `.gitignore`，請勿提交）：

```
ANTHROPIC_API_KEY=你的金鑰
```

啟動：

```bash
uv run streamlit run app.py
```

第一次使用會下載模型到本機快取（之後不再下載）：

| 模型 | 用途 | 大小（約） |
|---|---|---|
| `BAAI/bge-small-zh-v1.5`（fastembed） | 備審資料的向量檢索 | 約 0.1 GB |
| faster-whisper `large-v3-turbo` | 語音轉文字（預設，較準確） | 1.6 GB |
| faster-whisper `small` | 語音轉文字（較快，可在進階設定改選） | 0.5 GB |

不使用語音作答時，不需要下載語音模型；在進階設定關掉「語音作答」即可。語音轉文字用 PyAV 解碼，不需要另外安裝 ffmpeg。

## 使用流程

1. **設定畫面**：選面試風格設定檔、填目標系所、決定題數；上傳成績單與其他資料（至少成績單為必要，其餘可選）。
2. **確認成績單科目**：檢查表格，勾選要納入「專業知識」題的課程。
3. **開始面試**：每題可打字或錄音作答。送出空白或「不知道」會跳過，不評分也不呼叫模型。
4. **結果畫面**：看分數、題型分配與每題回饋，下載紀錄，或「再來一場」（設定與貼上的文字會保留）。

「進階設定」可以調整題型比重、固定專業知識題數、備案科目清單、亂數種子、是否追問、自我介紹語速與時限、語音模型。

## 隱私與紀錄

- 上傳的文字內容、成績單 PDF 會傳送到 Anthropic API 用來出題與抽取，請先去除身分證字號、電話、住址。成績單抽取會要求模型忽略姓名與學號。
- 所有上傳內容只放在記憶體（`st.session_state`），不寫硬碟；側邊欄的「清除所有資料」會清掉這個瀏覽器分頁的全部狀態。
- `traces/app.jsonl` 只記長度、次數、代碼與秒數，**不記**成績單的課名與成績、備審內容、你的回答、轉出的文字。
- 語音轉文字在本機進行，不計入每場 40 次的 API 呼叫上限。
- `.gitignore` 已排除 `.env`、`traces/`、`transcripts/`、`recordings/`、pdf、圖片與音檔。

## 專案結構

```
app.py                     Streamlit 應用（設定、面試、結果三個畫面）
interview_agent/
  profiles.py              面試風格設定檔（Pydantic 驗證）
  planner.py               題型分配與錨點選擇（純程式）
  session.py               一場面試的流程控制，不依賴 Streamlit
  interviewer.py           出題與引用檢查
  evaluator.py             評分
  materials.py / kb.py     上傳資料切段與向量檢索
  transcript.py            成績單抽取與相關度判斷
  availability.py          資料不足時的題型調整
  timing.py                自我介紹時間估計與實際語速
  stt.py / voice.py        語音轉文字與語音作答的狀態轉換
  theme.py                 配色、字級與 CSS（含對比檢查）
  config.py / llm.py / tracing.py
prompts/                   各 Agent 的 system prompt
profiles/                  面試風格設定檔（JSON）
data/sample/               虛構的示範備審資料
scripts/                   開發用腳本（見下）
tests/                     測試
```

### 面試風格設定檔

`profiles/*.json` 的主要欄位：`id`、`name`、`disclaimer`（免責聲明）、`sources`（資料來源）、`persona`（面試官名稱、口吻、追問深度）、`blueprint`（題型與比重）、`pools`（專業科目、解題情境、一般題題庫）。風格是資料，不是程式：要新增學校風格，複製一份 JSON 修改即可。

## 測試

```bash
uv run python -m pytest tests -q
```

測試全部使用假的 LLM 與假的轉文字，不呼叫 API、不下載模型。`tests/test_matrix.py` 是會真的呼叫 API 的評分前後對照測試，預設跳過，設定 `RUN_LLM_TESTS=1` 才會執行（會產生費用）。

## 開發腳本

```bash
uv run python scripts/check_contrast.py [--write-config]   # 檢查配色對比；--write-config 依 theme.py 重寫 .streamlit/config.toml
uv run python scripts/try_transcript.py                    # 手動試成績單抽取（只印數字）
uv run python scripts/try_stt.py <音檔> [--model small|large-v3-turbo]   # 手動試語音轉文字
uv run python scripts/make_test_audio.py [--only female|male]            # 用 edge-tts 產生測試語音（開發用；稿子會送到微軟線上服務）
uv run python run_session.py [題數]                         # 在終端機練習（使用 data/sample）
```

外觀統一由 `interview_agent/theme.py` 產生；要改配色或字級，改 `theme.py` 後重新產生 `.streamlit/config.toml`，測試會檢查兩者一致。

面試官角色圖可放在 `assets/avatar.png`（見 `assets/README.md`），沒有時會用 emoji 代替。

## 已知限制

- 自我介紹的時間預估與語音轉文字的等待時間，倍率都是估計值（後者用合成語音在開發機器上量到），請以自己的實測校準。
- 語音轉文字偶爾會把標點輸出成全形數字或把專有名詞寫錯（例如 Streamlit），確認畫面可以直接修改。
- 示範設定檔不代表任何學校的真實面試方式；評分是依固定標準的 LLM 判斷，只能當練習參考。
