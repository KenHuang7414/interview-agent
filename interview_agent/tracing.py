"""監控紀錄：每次呼叫往 traces/run.jsonl 寫一行，之後出錯可以回頭查。"""
import json
from datetime import datetime

from . import config


def log(**fields) -> None:
    config.TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), **fields}
    with config.TRACE_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
