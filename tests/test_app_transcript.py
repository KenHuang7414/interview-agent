"""A2.5：成績單的讀取、驗證警告、相關科目、確認與開始按鈕的停用。

AppTest 不能上傳檔案，所以用「貼上成績單文字」這條備案路徑走同一套流程。llm.ask 換成替身，不呼叫 API。
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from interview_agent import config, llm
from interview_agent.models import Question, Score
from interview_agent.transcript import RelevanceResult, Transcript
from test_transcript import NAMES, two_terms

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class TxLog(list):
    """記錄每次呼叫；transcript 是替身要回傳的成績單，relevant 是替身標出的相關課程編號。"""

    transcript: Transcript
    relevant: list
    boom: Exception | None


@pytest.fixture
def calls(monkeypatch, tmp_path):
    log = TxLog()
    log.transcript, log.relevant, log.boom = two_terms(), [1, 2], None
    log.users = []

    def fake_ask(agent, model_cls, system, user, **kwargs):
        log.append(agent)
        log.users.append(user)
        if kwargs.get("on_usage"):
            kwargs["on_usage"]({"agent": agent, "model": "fake", "input_tokens": 10, "output_tokens": 5, "seconds": 0.1})
        if log.boom and agent.startswith("transcript"):
            raise log.boom
        if model_cls is Transcript:
            return log.transcript
        if model_cls is RelevanceResult:
            return RelevanceResult(relevant_numbers=log.relevant)
        if model_cls is Question:
            return Question(question="一個概念題", cited_chunk_ids=[], is_general=True, reason="r")
        return Score(specificity=5, relevance=5, structure=5, reason="r", evidence_chunk_ids=[], suggestion="s")

    monkeypatch.setattr(llm, "ask", fake_ask)
    log.trace = tmp_path / "app.jsonl"
    monkeypatch.setattr(config, "APP_TRACE_FILE", log.trace)
    return log


def page_text(at) -> str:
    values = []
    for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.success, at.text):
        values += [e.value for e in group if isinstance(e.value, str)]
    return "\n".join(v for v in values if not v.lstrip().startswith("<style>"))


def click(at, text):
    next(b for b in at.button if text in b.label).click().run()
    assert not at.exception, at.exception


def has_button(at, text):
    return any(text in b.label for b in at.button)


def start_button(at):
    return next(b for b in at.button if "開始面試" in b.label)


def new_app(paste="這是貼上的成績單文字"):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    if paste is not None:
        next(t for t in at.text_area if "貼上成績單" in t.label).set_value(paste).run()
        assert not at.exception, at.exception
    return at


def test_without_a_transcript_nothing_blocks_starting_and_the_api_is_not_called(calls):
    at = new_app(paste=None)
    assert start_button(at).disabled is False and calls == []
    assert not has_button(at, "讀取成績單")


def test_selected_but_unread_transcript_disables_start_and_says_why(calls):
    at = new_app()
    assert has_button(at, "讀取成績單（還剩 5 次）")
    assert start_button(at).disabled is True
    assert "暫時不能開始面試：已選好成績單但還沒有讀取並確認" in page_text(at)
    assert calls == []  # 選好檔案不會自動呼叫 API


def test_reading_calls_the_api_once_and_streamlit_reruns_do_not_repeat_it(calls):
    at = new_app()
    click(at, "讀取成績單")
    assert calls == ["transcript_extract"]
    for _ in range(4):
        at.run()
    assert calls == ["transcript_extract"]
    assert at.session_state["tx_store"].attempts == 1
    assert start_button(at).disabled is True  # 還沒確認
    assert "請檢查表格後按「確認」" in page_text(at)


def test_a_consistent_transcript_shows_the_all_clear(calls):
    at = new_app()
    click(at, "讀取成績單")
    text = page_text(at)
    assert "吻合" in text and "不一致" not in text


def test_inconsistent_numbers_are_warned_above_the_table_with_term_and_both_numbers(calls):
    calls.transcript.terms[1].printed_credits = 9
    calls.transcript.terms[0].printed_average = 70.0
    at = new_app()
    click(at, "讀取成績單")
    warnings = "\n".join(w.value for w in at.warning)
    assert "113-2" in warnings and "4" in warnings and "9" in warnings and "不一致" in warnings
    assert "113-1" in warnings and "84" in warnings and "70" in warnings
    assert not any(name in warnings for name in NAMES)  # 警告裡沒有課名
    assert start_button(at).disabled is True  # 不一致只警告，不擋流程：確認後就能開始


def test_relevance_is_user_triggered_sends_only_names_and_is_cached_per_target(calls):
    at = new_app()
    click(at, "讀取成績單")
    assert next(b for b in at.button if "標出相關科目" in b.label).disabled is True  # 還沒填目標系所
    next(t for t in at.text_input if "目標系所" in t.label).set_value("資訊工程").run()
    assert calls == ["transcript_extract"]  # 填系所不會自動呼叫
    click(at, "標出相關科目")
    assert calls == ["transcript_extract", "transcript_relevance"]
    sent = calls.users[-1]
    assert "資訊工程" in sent and "機器學習概論" in sent and "體育(一)" not in sent and "113-1" not in sent
    click(at, "標出相關科目")  # 同一個系所：用快取
    assert calls == ["transcript_extract", "transcript_relevance"]


def test_confirming_enables_start_and_the_confirmed_courses_become_the_domain_pool(calls):
    at = new_app()
    click(at, "讀取成績單")
    click(at, "確認這")
    assert "已確認" in page_text(at) and start_button(at).disabled is False
    click(at, "開始面試")
    sess = at.session_state["sess"]
    assert sess.domain_private is True
    items = sess.profile.pools.domain_topics
    assert len(items) == 4 and any("機器學習概論（113-1，成績 80）" == i for i in items)  # 通識與體育預設不納入
    assert not any("體育" in i or "服務學習" in i for i in items)


def test_domain_questions_are_asked_from_the_confirmed_courses_and_names_stay_out_of_the_trace(calls):
    at = new_app()
    click(at, "讀取成績單")
    click(at, "確認這")
    next(t for t in at.toggle if "固定自我介紹" in t.label).set_value(False)
    next(t for t in at.toggle if "模擬模式" in t.label).set_value(False)
    next(s for s in at.slider if s.label == "題數").set_value(4)
    next(s for s in at.selectbox if s.label == "專業知識題數").select(4)  # 4 題全部是專業知識題
    at.run()
    click(at, "開始面試")
    assert at.session_state["sess"].plan == ["domain"] * 4
    for _ in range(3):
        at.chat_input[0].set_value("一個回答").run()
        click(at, "下一題")
    asks = [u for a, u in zip(calls, calls.users) if a == "interviewer"]
    assert len(asks) == 4
    used = [next(i for i in at.session_state["sess"].profile.pools.domain_topics if i in u) for u in asks]
    assert sorted(used) == sorted(at.session_state["sess"].profile.pools.domain_topics)  # 4 題用 4 門不同的課
    assert all("概念" in u and "不要編造" in u for u in asks)
    raw = calls.trace.read_text(encoding="utf-8")
    assert raw.strip()  # trace 有內容……
    assert not any(name in raw for name in NAMES) and "113-1" not in raw and "成績 8" not in raw  # ……但沒有課名、學期、成績
    assert '"agent": "transcript"' in raw  # transcript 事件有（只有數字）


def test_editing_the_target_department_or_rerunning_never_unconfirms(calls):
    at = new_app()
    click(at, "讀取成績單")
    click(at, "確認這")
    for _ in range(3):
        at.run()
    assert "已確認" in page_text(at) and start_button(at).disabled is False


def test_changing_the_transcript_requires_reading_and_confirming_again(calls):
    at = new_app("第一份成績單")
    click(at, "讀取成績單")
    click(at, "確認這")
    next(t for t in at.text_area if "貼上成績單" in t.label).set_value("另一份成績單").run()
    assert start_button(at).disabled is True and has_button(at, "讀取成績單")


def test_removing_the_transcript_unblocks_starting(calls):
    at = new_app()
    click(at, "讀取成績單")
    assert start_button(at).disabled is True
    next(t for t in at.text_area if "貼上成績單" in t.label).set_value("").run()
    assert start_button(at).disabled is False


def test_attempt_cap_is_five_reads_per_browser_session(calls):
    at = new_app("成績單 0")
    for i in range(5):
        if i:
            next(t for t in at.text_area if "貼上成績單" in t.label).set_value(f"成績單 {i}").run()
        click(at, "讀取成績單")
    assert calls.count("transcript_extract") == 5
    next(t for t in at.text_area if "貼上成績單" in t.label).set_value("成績單 5").run()
    read = next(b for b in at.button if "讀取成績單" in b.label)
    assert "還剩 0 次" in read.label and read.disabled is True
    assert calls.count("transcript_extract") == 5


def test_a_failed_extraction_shows_a_safe_message_and_counts_as_an_attempt(calls):
    calls.boom = ValueError("input_value={'name': '機器學習概論', 'grade': '85'}")
    at = new_app()
    click(at, "讀取成績單")
    errors = " ".join(e.value for e in at.error)
    assert "成績單抽取失敗" in errors and "ValueError" in errors
    assert not any(name in errors for name in NAMES) and "85" not in errors
    assert at.session_state["tx_store"].attempts == 1
    assert start_button(at).disabled is True
    raw = calls.trace.read_text(encoding="utf-8") if calls.trace.exists() else ""
    assert not any(name in raw for name in NAMES)
