"""監控紀錄：每次呼叫往 traces/run.jsonl 寫一行，之後出錯可以回頭查。"""
import json
from datetime import datetime
from pathlib import Path

from . import config


def log(*, trace_file: Path | None = None, **fields) -> None:
    """trace_file 不填就寫 traces/run.jsonl；App 會指定 traces/app.jsonl。"""
    path = trace_file or config.TRACE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), **fields}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
