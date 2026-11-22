"""A2.5：成績單的讀取、驗證警告、相關科目、確認與開始按鈕的停用。

AppTest 不能上傳檔案，所以用「貼上成績單文字」這條備案路徑走同一套流程。llm.ask 換成替身，不呼叫 API。
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from interview_agent import config, llm
from interview_agent.models import Question, Score
from interview_agent.transcript import RelevanceResult, Transcript
from test_transcript import NAMES, levels_result, two_terms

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
            return levels_result(log.relevant)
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
    assert "資訊工程" in sent and "機器學習概論" in sent and "113-1" not in sent
    assert "體育(一)" not in sent and "服務學習" in sent  # 體預設排除；通識的課會送去判斷
    click(at, "標出相關科目")  # 同一個系所：用快取
    assert calls == ["transcript_extract", "transcript_relevance"]


def test_without_a_target_department_the_button_is_disabled_with_a_hint_and_no_call_is_made(calls):
    at = new_app()
    click(at, "讀取成績單")
    button = next(b for b in at.button if "標出相關科目" in b.label)
    assert button.disabled is True
    assert "請先填目標系所" in page_text(at)
    at.run()
    assert calls == ["transcript_extract"]  # 沒有任何相關性呼叫
    next(t for t in at.text_input if "目標系所" in t.label).set_value("資訊工程").run()
    assert next(b for b in at.button if "標出相關科目" in b.label).disabled is False
    assert "請先填目標系所" not in page_text(at)
    next(t for t in at.text_input if "目標系所" in t.label).set_value("   ").run()  # 只有空白也算沒填
    assert next(b for b in at.button if "標出相關科目" in b.label).disabled is True


def test_relevance_cache_survives_streamlit_reruns_and_counts_once(calls):
    at = new_app()
    click(at, "讀取成績單")
    next(t for t in at.text_input if "目標系所" in t.label).set_value("資訊工程").run()
    click(at, "標出相關科目")
    for _ in range(3):
        at.run()
    assert calls.count("transcript_relevance") == 1
    assert at.session_state["tx_store"].relevance_attempts == 1
    assert ("資訊工程" in {k[1] for k in at.session_state["tx_store"].relevance_cache})


def test_confirming_enables_start_and_the_confirmed_courses_become_the_domain_pool(calls):
    at = new_app()
    click(at, "讀取成績單")
    click(at, "確認這")
    assert "已確認" in page_text(at) and start_button(at).disabled is False
    click(at, "開始面試")
    sess = at.session_state["sess"]
    assert sess.domain_private is True
    items = sess.profile.pools.domain_topics
    assert len(items) == 5 and any("機器學習概論（113-1，成績 80）" == i for i in items)  # 還沒標相關科目：除了體、勞，全部預設納入
    assert not any("體育" in i for i in items) and any("服務學習" in i for i in items)  # 體預設排除；通識不再被規則排除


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
    pool = at.session_state["sess"].profile.pools.domain_topics
    used = [next(i for i in pool if i in u) for u in asks]
    assert len(set(used)) == 4 and set(used) <= set(pool)  # 4 題用 4 門不同的課（池子有 5 門）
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


# ---------- 單一表格、三級相關度、按鈕、勾選狀態 ----------
# two_terms() 依成績由低到高的列順序：作業系統 70、機器學習概論 80、體育(一) 88、資料結構 90、微積分 100、服務學習 P
ORDER = ["作業系統", "機器學習概論", "體育(一)", "資料結構", "微積分", "服務學習"]
# 送去判斷的候選課編號（不含體育）：1 機器學習概論、2 資料結構、3 服務學習、4 微積分、5 作業系統
LEVELS = {1: "高", 2: "中", 3: "低", 4: "中", 5: "高"}


def read_transcript(calls, relevant=None, target="資訊工程"):
    if relevant is not None:
        calls.relevant = relevant
    at = new_app()
    click(at, "讀取成績單")
    next(t for t in at.text_input if "目標系所" in t.label).set_value(target).run()
    return at


def judge(at):
    click(at, "標出相關科目")


def tx_hash(at):
    return next(iter(at.session_state["tx_include"]))


def names_by_id(at):
    store = at.session_state["tx_store"]
    return {r.id: r.name for r in transcript_rows(store.get(tx_hash(at)).transcript)}


def transcript_rows(t):
    from interview_agent import transcript as tr

    return tr.rows(t)


def included(at):
    names = names_by_id(at)
    return {names[i] for i, v in at.session_state["tx_include"][tx_hash(at)].items() if v}


def table_order(at):
    h = tx_hash(at)
    base = at.session_state["tx_base"][(h, at.session_state["tx_ver"].get(h, 0))]
    return list(base["課名"])


def user_edits(at, **by_name):
    """模擬使用者在表格勾選或取消（用 data_editor 自己的 edited_rows 狀態）。"""
    order = table_order(at)
    rows = {str(order.index(name)): {"納入": v} for name, v in by_name.items()}
    at.session_state[at.data_editor[0].key] = {"edited_rows": rows, "added_rows": [], "deleted_rows": []}
    at.run()
    assert not at.exception, at.exception


def counter_text(at):
    import re

    m = re.search(r"已納入 \*\*(\d+) / 共 (\d+)\*\* 門", page_text(at))
    return (int(m.group(1)), int(m.group(2))) if m else None


def test_a_single_table_lists_every_course_with_a_read_only_relevance_column(calls):
    at = read_transcript(calls)
    assert len(at.data_editor) == 1 and "全部課程" not in page_text(at)  # 沒有「相關／全部」兩區，也沒有摺疊區
    h = tx_hash(at)
    base = at.session_state["tx_base"][(h, 0)]
    assert list(base.columns) == ["_id", "納入", "學期", "課名", "學分", "成績", "相關度"]
    assert len(base) == 6 and set(base["課名"]) >= {"體育(一)", "服務學習"}  # 體育與服務學習也在同一張表
    rel = dict(zip(base["課名"], base["相關度"]))
    assert rel["體育(一)"] == "低" and rel["資料結構"] == "—"  # 體直接是低；其他還沒判斷


def test_rows_are_sorted_once_by_grade_and_never_jump(calls):
    at = read_transcript(calls, LEVELS)
    assert table_order(at) == ORDER  # 70、80、88、90、100、P
    judge(at)
    assert table_order(at) == ORDER  # 判斷完相關度不重排
    user_edits(at, 作業系統=False, 服務學習=True)
    assert table_order(at) == ORDER  # 使用者勾選不重排
    for label in ("全部勾選", "全部取消", "恢復預設"):
        click(at, label)
        assert table_order(at) == ORDER


def test_default_checks_follow_the_levels_and_ti_lao_are_never_checked(calls):
    at = read_transcript(calls, LEVELS)
    assert counter_text(at) == (5, 6)  # 還沒判斷：除了體育，全部預設納入
    judge(at)
    assert included(at) == {"機器學習概論", "資料結構", "微積分", "作業系統"}  # 高、中勾；低（服務學習）與體育不勾
    assert counter_text(at) == (4, 6)
    assert "體育(一)" not in included(at)


def test_the_three_buttons_and_the_counter(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    assert counter_text(at) == (4, 6)
    click(at, "全部勾選")
    assert counter_text(at) == (6, 6) and len(included(at)) == 6  # 包含體育與服務學習
    click(at, "全部取消")
    assert counter_text(at) == (0, 6) and included(at) == set()
    click(at, "恢復預設")
    assert counter_text(at) == (4, 6) and "體育(一)" not in included(at)


def test_manual_checks_survive_reruns_and_only_reset_restores_the_defaults(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    user_edits(at, 作業系統=False, 服務學習=True)
    assert included(at) == {"機器學習概論", "資料結構", "微積分", "服務學習"}
    for _ in range(4):
        at.run()  # Streamlit 重跑
        assert included(at) == {"機器學習概論", "資料結構", "微積分", "服務學習"}
    assert counter_text(at) == (4, 6)
    click(at, "恢復預設")
    assert included(at) == {"機器學習概論", "資料結構", "微積分", "作業系統"}  # 只有按恢復預設才還原


def test_manual_checks_survive_a_new_relevance_judgement_while_the_rest_follow_the_new_defaults(calls):
    at = read_transcript(calls, relevant={1: "高", 2: "高", 3: "高", 4: "高", 5: "高"}, target="資訊工程")
    user_edits(at, 作業系統=False)  # 判斷之前就手動取消
    calls.relevant = {1: "低", 2: "高", 3: "低", 4: "低", 5: "高"}
    next(t for t in at.text_input if "目標系所" in t.label).set_value("電機工程").run()
    judge(at)
    assert included(at) == {"資料結構"}  # 新預設：只有資料結構、作業系統為高；作業系統是手動取消的，保留取消


def test_all_courses_can_be_freely_checked_including_low_and_ti(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    user_edits(at, 服務學習=True)
    assert "服務學習" in included(at)
    click(at, "全部取消")
    user_edits(at, 作業系統=True)
    assert included(at) == {"作業系統"}


def test_overly_loose_judgement_warns_with_numbers_only(calls):
    at = read_transcript(calls, {1: "高", 2: "高", 3: "中", 4: "高", 5: "中"})  # 5 門候選全高或中；加上體育共 6 門，5/6 = 83%
    judge(at)
    warnings = " ".join(w.value for w in at.warning)
    assert "判斷可能過鬆" in warnings and "5 / 6" in warnings and "83%" in warnings and "80%" in warnings
    assert not any(name in warnings for name in NAMES)  # 只有數字，沒有課名


def test_a_reasonable_judgement_shows_no_loose_warning(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    assert not any("過鬆" in w.value for w in at.warning)


def test_confirm_button_shows_the_included_count_and_domain_pool_uses_only_included_courses(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    assert any("確認這 4 門課" in b.label for b in at.button)
    user_edits(at, 作業系統=False, 服務學習=True)  # 取消一門、加回一門
    assert any("確認這 4 門課" in b.label for b in at.button)
    click(at, "確認這")
    click(at, "開始面試")
    sess = at.session_state["sess"]
    pool = sess.profile.pools.domain_topics
    assert sess.domain_private is True and len(pool) == 4
    joined = " ".join(pool)
    assert "服務學習" in joined and "作業系統" not in joined and "體育" not in joined  # 只用已納入的課


def test_changing_the_checks_after_confirming_requires_confirming_again(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    click(at, "確認這")
    assert "已確認" in page_text(at)
    user_edits(at, 資料結構=False)
    assert "已確認" not in page_text(at) and any("確認這 3 門課" in b.label for b in at.button)
    assert next(b for b in at.button if "開始面試" in b.label).disabled is True


def test_the_relevance_call_sends_course_names_only_and_ti_lao_are_never_sent(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    sent = calls.users[-1]
    assert "體育(一)" not in sent and "113-1" not in sent and "70" not in sent
    assert calls.count("transcript_relevance") == 1


def test_selection_and_confirmation_survive_leaving_and_returning_to_the_setup_screen(calls):
    at = read_transcript(calls, LEVELS)
    judge(at)
    user_edits(at, 作業系統=False, 服務學習=True)
    click(at, "確認這")
    expected = included(at)
    click(at, "開始面試")
    assert at.session_state["stage"] == "interview"
    at.session_state["stage"] = "setup"  # 等同「再來一場」回到設定畫面
    at.run()
    assert not at.exception, at.exception
    assert included(at) == expected and counter_text(at) == (4, 6)  # 手動勾選還在
    assert "已確認" in page_text(at) and next(b for b in at.button if "開始面試" in b.label).disabled is False
    assert table_order(at) == ORDER
