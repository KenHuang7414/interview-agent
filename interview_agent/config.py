"""集中放模型名稱與路徑，要換模型只改這裡。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DIR = ROOT / "prompts"
TRACE_FILE = ROOT / "traces" / "run.jsonl"

# 一般呼叫用的模型（便宜）。
MODEL_FAST = "claude-haiku-5-5"
# 如果執行時錯誤訊息說這個模型不支援結構化輸出（structured outputs），
# 就把上面那行改成 "claude-sonnet-5-5" 再試一次。
MODEL_STRONG = "claude-sonnet-5-5"

# App 專用的設定。
PROFILE_DIR = ROOT / "profiles"
ASSET_DIR = ROOT / "assets"
APP_TRACE_FILE = ROOT / "traces" / "app.jsonl"
MAX_API_CALLS_PER_SESSION = 40  # 每場面試最多呼叫幾次 API，避免意外花費
FOLLOWUP_THRESHOLD = 3.5  # 評分平均低於這個值，且設定檔允許追問時，由程式觸發追問
MAX_TRANSCRIPT_ATTEMPTS = 5  # 每個瀏覽器 session 最多讀取幾次成績單（重複的檔案用快取，不算次數）
MAX_RELEVANCE_ATTEMPTS = 5  # 每個瀏覽器 session 最多標幾次「相關科目」

# 語音作答（本機 faster-whisper，音訊不送到任何 API，也不計入上面的 API 呼叫上限）。
STT_DEFAULT_MODEL = "large-v3-turbo"  # 較準確；small 比較快
# 預估轉文字時間 = 錄音秒數 × 這個倍率。
# 注意：這兩個值是用合成語音（edge-tts 的台灣女聲，約 20 秒的錄音）在這台電腦的 CPU 上量到的，
# large-v3-turbo 約 0.53–0.62、small 約 0.26–0.38；換電腦或換成真人錄音會不一樣，只當預估。
STT_REALTIME_RATIO = {"large-v3-turbo": 0.6, "small": 0.3}
