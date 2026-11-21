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


def set_toggle(at, text, value):
    next(t for t in at.toggle if text in t.label).set_value(value)


def start_app(*, fixed_seed=False, simulation=False, intro=False):
    """預設把「模擬模式」與「固定自我介紹開場」關掉：這個檔案測的是原本的流程（開場就出題、答完看評分）。
    兩個開關預設是開的，它們的測試在 test_app_modes.py。"""
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    set_toggle(at, "模擬模式", simulation)
    set_toggle(at, "固定自我介紹開場", intro)
    if fixed_seed:
        next(c for c in at.checkbox if "固定亂數種子" in c.label).check()
    at.run()
    click(at, "開始面試")
    assert not at.exception, at.exception
    return at


def test_fixed_seed_is_used_for_the_plan(calls, no_real_trace_written):
    at = start_app(fixed_seed=True)
    plan = [e["text"] for e in at.session_state["sess"].events if e["tag"] == "plan"]
    assert "seed=42" in plan[0]


def plan_text(at):
    return [e["text"] for e in at.session_state["sess"].events if e["tag"] == "plan"][0]


def test_ticking_fixed_seed_and_starting_in_the_same_run_uses_seed_42(calls, no_real_trace_written):
    """勾選「固定亂數種子」與按「開始面試」在同一次執行送出時，開始按鈕不能讀到上一次執行存下的過期設定。"""
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    next(c for c in at.checkbox if "固定亂數種子" in c.label).check()
    next(b for b in at.button if "開始面試" in b.label).click()
    at.run()  # 兩個動作一起送出，中間沒有任何重跑
    assert not at.exception, at.exception
    assert at.session_state["sess"].seed == 42
    assert "seed=42）" in plan_text(at)


def test_editing_the_seed_and_starting_in_the_same_run_uses_the_new_value(calls, no_real_trace_written):
    """輸入框的值也不能是舊的。42 是預設值，所以改填 7 才分辨得出來。

    輸入框要先勾選、等重跑完成才會解除停用（AppTest 與真人都不能操作停用中的輸入框）。
    """
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(c for c in at.checkbox if "固定亂數種子" in c.label).check().run()
    next(n for n in at.number_input if "亂數種子" in n.label).set_value(7)
    next(b for b in at.button if "開始面試" in b.label).click()
    at.run()  # 填數字與按開始一起送出
    assert not at.exception, at.exception
    assert at.session_state["sess"].seed == 7
    assert "seed=7）" in plan_text(at)


def test_two_fixed_seed_sessions_get_the_same_plan(calls, no_real_trace_written):
    plans = []
    for _ in range(2):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        next(c for c in at.checkbox if "固定亂數種子" in c.label).check()
        next(b for b in at.button if "開始面試" in b.label).click()
        at.run()
        plans.append(at.session_state["sess"].plan)
    assert plans[0] == plans[1]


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
