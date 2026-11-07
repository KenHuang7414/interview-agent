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
