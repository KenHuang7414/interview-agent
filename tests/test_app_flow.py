"""用 Streamlit 的 AppTest 無頭驗證 app.py 的流程。llm.ask 換成替身，不呼叫 API，也不寫 traces。

驗證重點：每一次 LLM 呼叫只在狀態轉換時發生一次，Streamlit 重新執行腳本不會重複呼叫。
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from interview_agent import config, llm
from interview_agent.models import Question, Score

APP = str(Path(__file__).resolve().parent.parent / "app.py")
BUDGET = 7  # 縮小每場呼叫上限，才能在測試裡驗證「停止」


@pytest.fixture
def calls(monkeypatch):
    """換掉 llm.ask，回傳記錄每次呼叫的 list。紀錄檔與呼叫上限也換掉。"""
    log: list[str] = []

    def fake_ask(agent, model_cls, system, user, **kwargs):
        log.append(agent)
        if model_cls is Question:
            return Question(question=f"替身題目 {len(log)}", cited_chunk_ids=[], is_general=True, reason="r")
        return Score(specificity=2, relevance=2, structure=2, reason="r", evidence_chunk_ids=[], suggestion="s")

    monkeypatch.setattr(llm, "ask", fake_ask)
    monkeypatch.setattr(config, "APP_TRACE_FILE", None)  # app 在按下開始時才讀 config
    monkeypatch.setattr(config, "MAX_API_CALLS_PER_SESSION", BUDGET)
    return log


@pytest.fixture
def no_real_trace_written():
    """整個測試期間，traces/app.jsonl 不可以有任何變動。"""
    path = config.ROOT / "traces" / "app.jsonl"
    before = (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None
    yield
    after = (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None
    assert before == after


def labels(at):
    return [b.label for b in at.button]


def click(at, text):
    next(b for b in at.button if text in b.label).click().run()


def start_app(*, fixed_seed=False):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    if fixed_seed:
        next(c for c in at.checkbox if "固定亂數種子" in c.label).check().run()
    click(at, "開始面試")
    assert not at.exception, at.exception
    return at


def test_fixed_seed_is_used_for_the_plan(calls, no_real_trace_written):
    at = start_app(fixed_seed=True)
    plan = [e["text"] for e in at.session_state["sess"].events if e["tag"] == "plan"]
    assert "seed=42" in plan[0]


def test_starting_calls_the_model_once_and_idle_reruns_add_nothing(calls, no_real_trace_written):
    at = start_app()
    assert calls == ["interviewer"]
    for _ in range(5):
        at.run()
    assert calls == ["interviewer"]
    assert not at.exception


def test_answer_is_scored_once_and_followup_happens_at_most_once(calls, no_real_trace_written):
    at = start_app()
    at.chat_input[0].set_value("很短的回答").run()
    for _ in range(3):
        at.run()
    assert calls == ["interviewer", "evaluator"]

    click(at, "接受追問")
    for _ in range(3):
        at.run()
    assert calls == ["interviewer", "evaluator", "interviewer"]

    at.chat_input[0].set_value("追問的回答").run()
    assert calls == ["interviewer", "evaluator", "interviewer", "evaluator"]
    assert not any("接受追問" in label for label in labels(at))  # 追問的分數再低，也不會有第二次追問
    assert any("下一題" in label for label in labels(at))


def test_blank_answer_does_not_call_the_scorer(calls, no_real_trace_written):
    at = start_app()
    at.chat_input[0].set_value("不知道").run()
    assert calls == ["interviewer"]
    assert any("下一題" in label for label in labels(at))


def test_budget_stops_the_session_and_result_shows_a_dash(calls, no_real_trace_written):
    at = start_app()
    for _ in range(40):  # 保險上限，避免流程出錯時無限迴圈
        if any("查看目前結果" in label for label in labels(at)):
            break
        if at.chat_input:
            at.chat_input[0].set_value("很短的回答").run()
        elif any("接受追問" in label for label in labels(at)):
            click(at, "接受追問")
        else:
            click(at, "下一題")
    assert len(calls) == BUDGET  # 到上限就停，第 8 次沒有送出
    assert at.session_state["budget_hit"] is True
    assert not at.chat_input  # 達到上限後不再提供輸入框
    assert any("達到上限" in e.value for e in at.error)

    click(at, "查看目前結果")
    assert not at.exception, at.exception
    texts = [m.value for m in at.markdown]
    assert any("備審類題目引用錨點段落" in t and "—" in t for t in texts)  # 沒有檢索類題目
    assert len(calls) == BUDGET  # 看結果不會再呼叫
