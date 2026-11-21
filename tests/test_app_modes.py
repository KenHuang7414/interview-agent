"""A3 模擬模式、A4 自我介紹開場與時間預估、A1／A2 設定畫面的 AppTest。llm.ask 換成替身，不呼叫 API。"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from interview_agent import config, llm, profiles
from interview_agent.models import Question, Score

APP = str(Path(__file__).resolve().parent.parent / "app.py")
KIND_LABELS = [profiles.KIND_LABELS[k] for k in profiles.KINDS]

# 模擬模式在結果頁之前，畫面上不可以出現的東西
FORBIDDEN_BEFORE_RESULT = [
    'class="scorecard"', 'class="avg-big"', "score-row", "/ 5", "理由", "建議", "規劃本場", "引用檢查", "原規劃",
    "錨點", "檢索", "追問", "具體程度", "切題程度", "條理", "出題理由", *KIND_LABELS,
]


class CallLog(list):
    """記錄每次呼叫的 agent 名稱；score 是替身評分的分數，測試可以改。"""

    score: dict


@pytest.fixture
def calls(monkeypatch):
    log = CallLog()
    score = {"value": 5}

    def fake_ask(agent, model_cls, system, user, **kwargs):
        log.append(agent)
        if kwargs.get("on_usage"):  # 真正的 llm.ask 會回報用量；活動面板的「呼叫」事件靠它
            kwargs["on_usage"]({"agent": agent, "model": "fake", "input_tokens": 10, "output_tokens": 5, "seconds": 0.1})
        if model_cls is Question:
            return Question(question=f"替身題目{len(log)}", cited_chunk_ids=[], is_general=True, reason="這是出題理由")
        v = score["value"]
        return Score(specificity=v, relevance=v, structure=v, reason="這是評分理由", evidence_chunk_ids=[], suggestion="這是建議")

    monkeypatch.setattr(llm, "ask", fake_ask)
    monkeypatch.setattr(config, "APP_TRACE_FILE", None)
    log.score = score  # 讓測試能改分數
    return log


def page_text(at) -> str:
    """畫面上所有文字（含側欄），不含 <style> 那一大段 CSS。"""
    values = []
    for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.success, at.text, at.subheader, at.header):
        values += [e.value for e in group if isinstance(e.value, str)]
    values += [f"{m.label} {m.value}" for m in at.metric]
    return "\n".join(v for v in values if not v.lstrip().startswith("<style>"))


def labels(at):
    return [b.label for b in at.button]


def click(at, text):
    next(b for b in at.button if text in b.label).click().run()


def new_app(*, simulation, intro, n=None):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    next(t for t in at.toggle if "模擬模式" in t.label).set_value(simulation)
    next(t for t in at.toggle if "固定自我介紹" in t.label).set_value(intro)
    if n is not None:
        next(s for s in at.slider if s.label == "題數").set_value(n)
    at.run()
    click(at, "開始面試")
    assert not at.exception, at.exception
    return at


def answer(at, text="一個還不錯的回答"):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception


def intro_answer(at, text):
    next(t for t in at.text_area if t.key == "intro_text").set_value(text)
    next(b for b in at.button if "送出自我介紹" in b.label).click()
    at.run()
    assert not at.exception, at.exception


# ---------- A3：模擬模式 ----------


def test_both_switches_are_on_by_default_and_labeled_as_specified():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    toggles = {t.label: t.value for t in at.toggle}
    assert toggles["模擬模式（全部答完才看評分）"] is True and toggles["固定自我介紹開場"] is True


def test_simulation_mode_never_shows_scores_reasons_anchors_or_kinds_before_the_result(calls):
    calls.score["value"] = 5  # 高分：不追問，流程簡單
    at = new_app(simulation=True, intro=False, n=4)
    seen = [page_text(at)]
    for _ in range(4):
        answer(at)
        seen.append(page_text(at))
        if at.session_state["stage"] == "result":
            break
    assert at.session_state["stage"] == "result"  # 最後一題答完直接進結果頁
    # 結果頁以外的每一個畫面，都不能出現這些字
    for text in seen[:-1]:
        hits = [w for w in FORBIDDEN_BEFORE_RESULT if w in text]
        assert not hits, hits
        assert "替身題目" in text or "已收到" in text


def test_simulation_mode_scores_in_the_background_and_goes_straight_to_the_next_question(calls):
    at = new_app(simulation=True, intro=False, n=4)
    assert calls == ["interviewer"]
    answer(at)
    assert calls == ["interviewer", "evaluator", "interviewer"]  # 評分照常執行，然後自動出下一題
    assert not any("下一題" in b for b in labels(at)) and not at.session_state["sess"].current.complete
    assert "替身題目3" in page_text(at)


def test_simulation_mode_still_follows_up_on_the_hidden_score_but_shows_no_marker(calls):
    calls.score["value"] = 2  # 低分：由隱藏的分數觸發追問
    at = new_app(simulation=True, intro=False, n=4)
    answer(at, "很短")
    assert calls == ["interviewer", "evaluator", "interviewer"]
    sess = at.session_state["sess"]
    assert sess.current.is_followup  # 確實是追問
    text = page_text(at)
    assert "追問" not in text and "原規劃" not in text and "低於" not in text  # 但畫面不標示，也不說分數
    assert not any("接受追問" in b for b in labels(at))


def test_simulation_mode_sidebar_lists_only_call_counts_before_the_result(calls):
    at = new_app(simulation=True, intro=False, n=4)
    answer(at)
    side = "\n".join(e.value for e in at.sidebar.markdown if isinstance(e.value, str))
    assert "呼叫 #" in side  # 用量事件還在
    assert not any(w in side for w in ("規劃本場", "引用檢查", "錨點", "評分：", "檢索", "決定", "題型"))


def test_simulation_result_page_shows_every_score_card_at_once(calls):
    calls.score["value"] = 4
    at = new_app(simulation=True, intro=True, n=4)
    intro_answer(at, "我是同學，喜歡寫程式。")
    for _ in range(4):
        answer(at)
    assert at.session_state["stage"] == "result"
    text = page_text(at)
    assert text.count('class="scorecard"') == 5  # 自我介紹 + 4 題，一次全部攤開
    assert "整體平均" in text  # 結果頁才有統計；這時活動面板與所有細節都可以顯示了
    assert "自我介紹（不計入題數與整體平均）" in text


def test_normal_mode_still_shows_the_score_card_and_the_followup_prompt_after_each_answer(calls):
    calls.score["value"] = 2
    at = new_app(simulation=False, intro=False, n=4)
    answer(at, "很短")
    text = page_text(at)
    assert 'class="scorecard"' in text and "接受追問" in " ".join(labels(at)) and "低於" in text
    assert any("規劃本場" in e.value for e in at.sidebar.markdown)  # 關閉時維持現有行為：活動面板列出決定


# ---------- A4：自我介紹開場 ----------


def test_intro_is_the_fixed_first_question_with_no_llm_call(calls):
    at = new_app(simulation=False, intro=True, n=4)
    assert calls == []  # 不呼叫 LLM 出題
    text = page_text(at)
    assert "請先做一個自我介紹。" in text and "自我介紹" in text
    assert "第 1 / 共 4 題" not in text  # 不算在題數裡
    assert any("送出自我介紹" in b for b in labels(at))


def test_intro_shows_a_live_time_estimate_and_the_calibration_note(calls):
    at = new_app(simulation=False, intro=True)
    next(t for t in at.text_area if t.key == "intro_text").set_value("字" * 405).run()  # 405 / 4.5 = 90 秒
    text = page_text(at)
    assert "預估約 90 秒，不足時限 120 秒 30 秒（這只是估計）" in text
    assert "請用自己念一次計時校準" in text
    next(t for t in at.text_area if t.key == "intro_text").set_value("字" * 600).run()
    assert "預估約 133 秒，超過時限 120 秒 13 秒" in page_text(at)


def test_intro_is_scored_separately_without_a_followup_and_the_estimate_shows_after_scoring(calls):
    calls.score["value"] = 1
    at = new_app(simulation=False, intro=True, n=4)
    intro_answer(at, "字" * 450)
    assert calls == ["evaluator"]  # 只有評分，沒有出題
    assert not any("接受追問" in b for b in labels(at))  # 自我介紹不追問
    text = page_text(at)
    assert 'class="scorecard"' in text and "預估約 100 秒，不足時限 120 秒 20 秒" in text
    click(at, "下一題")
    assert calls == ["evaluator", "interviewer"]
    assert "第 1 / 共 4 題" in page_text(at)


def test_intro_with_simulation_on_goes_straight_to_the_first_real_question(calls):
    at = new_app(simulation=True, intro=True, n=4)
    intro_answer(at, "我的自我介紹")
    assert calls == ["evaluator", "interviewer"]
    text = page_text(at)
    assert "第 1 / 共 4 題" in text and 'class="scorecard"' not in text


def test_intro_off_goes_back_to_asking_the_first_question_on_start(calls):
    at = new_app(simulation=False, intro=False)
    assert calls == ["interviewer"] and at.session_state["sess"].intro_turn is None


# ---------- A1／A2：設定畫面 ----------


def test_setup_screen_has_the_four_upload_fields_and_the_target_department():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    text = page_text(at)
    for label in ("成績單", "書審資料", "研究計畫", "讀書計畫"):
        assert label in text
    assert any("目標系所" in t.label for t in at.text_input)
    paste_labels = [t.label for t in at.text_area]
    assert all(any(f"貼上{x}" in l for l in paste_labels) for x in ("成績單", "書審資料", "研究計畫", "讀書計畫"))


def test_quota_names_the_missing_fields_and_the_start_button_stays_enabled_without_a_transcript():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    # 預設是「通用」設定檔（備審資料、專業知識、解題方式）：沒有上傳任何資料，備審資料題會歸零；
    # 專業知識有設定檔預設的科目清單，所以仍然可以出
    text = page_text(at)
    assert "未上傳書審資料，本場不出此類題" in text
    assert next(b for b in at.button if "開始面試" in b.label).disabled is False


def test_pasted_portfolio_text_brings_the_kind_back_into_the_quota(monkeypatch):
    monkeypatch.setattr(config, "APP_TRACE_FILE", None)
    import numpy as np
    from interview_agent import kb

    monkeypatch.setattr(kb, "embed", lambda texts: np.ones((len(texts), 4), dtype=np.float32) / 2)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    box = next(t for t in at.text_area if "貼上書審資料" in t.label)
    box.set_value("## 自傳\n" + "我從高中開始自學程式，喜歡把問題拆成小步驟。" * 12).run()
    assert not at.exception, at.exception
    assert "未上傳書審資料" not in page_text(at)
    assert "備審資料" in page_text(at)


def test_specified_domain_count_shows_in_the_quota():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(s for s in at.selectbox if s.label == "專業知識題數").select(3).run()
    assert not at.exception, at.exception
    assert "專業知識 3 題" in page_text(at)
