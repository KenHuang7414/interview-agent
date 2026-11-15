"""測試共用設定。"""
import os

import pytest

from interview_agent import config


@pytest.fixture(autouse=True)
def isolate_trace_file(tmp_path, monkeypatch):
    """離線測試不可以寫進真正的 traces/run.jsonl（tracing.log 沒指定檔案時的預設位置）。

    會呼叫 API 的邊界測試（RUN_LLM_TESTS=1）維持原本的行為。
    """
    if os.getenv("RUN_LLM_TESTS") != "1":
        monkeypatch.setattr(config, "TRACE_FILE", tmp_path / "run.jsonl")
