"""語音作答接進 app：用 AppTest 與假的模型、假的轉文字，不載入 faster-whisper、不呼叫 API。"""
import importlib.util
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from interview_agent import config, llm, stt, voice
from interview_agent.models import Question, Score
from test_stt import wav_bytes

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
TRANSCRIPT_TEXT = "三項交握的流程是客戶端先送 SYN"
EDITED_TEXT = "三向交握的流程是客戶端先送 SYN，再回 ACK"


class Env:
    """假的環境：記錄載入了哪個模型、轉了幾次；轉文字的結果與錯誤由測試設定。"""

    def __init__(self):
        self.loaded, self.transcribed = [], 0
        self.result = stt.Transcription(TRANSCRIPT_TEXT, 12.5, 10.0, 7.5)
        self.load_error = None
        self.transcribe_error = None
        self.trace = None


@pytest.fixture
def env(monkeypatch, tmp_path):
    e = Env()
    e.trace = tmp_path / "app.jsonl"
    llm_calls = []

    def fake_ask(agent, model_cls, system, user, **kwargs):
        llm_calls.append(agent)
        if model_cls is Question:
            return Question(question=f"替身題目{len(llm_calls)}", cited_chunk_ids=[], is_general=True, reason="r")
        return Score(specificity=5, relevance=5, structure=5, reason="r", evidence_chunk_ids=[], suggestion="s")

    def fake_load(name):
        if e.load_error:
            raise e.load_error
        e.loaded.append(name)
        return f"MODEL:{name}"

    def fake_transcribe(audio_bytes, model):
        e.transcribed += 1
        assert isinstance(audio_bytes, bytes) and audio_bytes[:4] == b"RIFF"
        if e.transcribe_error:
            raise e.transcribe_error
        return e.result

    monkeypatch.setattr(llm, "ask", fake_ask)
    monkeypatch.setattr(config, "APP_TRACE_FILE", e.trace)
    monkeypatch.setattr(stt, "load_model", fake_load)
    monkeypatch.setattr(stt, "transcribe", fake_transcribe)
    e.llm_calls = llm_calls
    st.cache_resource.clear()  # load_stt_model 是 cache_resource：不要把上一個測試的假模型帶過來
    yield e
    st.cache_resource.clear()


def start(intro=False, setup=None):
    """設定畫面 → 開始面試（非模擬模式，這樣答完看得到評分）。"""
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(t for t in at.toggle if "固定自我介紹" in t.label).set_value(intro)
    next(t for t in at.toggle if "模擬模式" in t.label).set_value(False)
    if setup:
        setup(at)
    at.run()
    next(b for b in at.button if "開始面試" in b.label).click().run()
    assert not at.exception, at.exception
    return at


def record(at):
    """按下錄音並停止：錄音元件得到一段 wav，腳本重跑。"""
    at.audio_input[0].set_value(("clip.wav", wav_bytes(2.0), "audio/wav")).run()
    assert not at.exception, at.exception
    return at


def button(at, text):
    return next(b for b in at.button if text in b.label)


def page_text(at):
    values = []
    for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.text_area):
        values += [str(getattr(e, "value", "")) for e in group]
    values += [str(c.label) for c in at.text_area]
    return "\n".join(v for v in values if not v.lstrip().startswith("<style>"))


def answer_records(env):
    lines = env.trace.read_text(encoding="utf-8").splitlines() if env.trace.exists() else []
    return [r for r in map(json.loads, lines) if r.get("event") == "answer_input"]


# ---------- 錄音 → 確認 → 送出 ----------


def test_the_voice_zone_sits_above_the_chat_input_and_below_the_question(env):
    at = start()
    assert len(at.audio_input) == 1 and at.audio_input[0].sample_rate == 16000
    assert at.chat_input  # 打字照常可用
    assert "語音作答" in page_text(at)


def test_record_confirm_submit_goes_through_the_normal_evaluation(env):
    at = start()
    calls_before = len(env.llm_calls)
    record(at)

    # 確認中：可修改的文字框、錄音長度、兩個按鈕；原本的輸入框與錄音元件都不見
    editor = next(t for t in at.text_area if "轉出的文字" in t.label)
    assert editor.value == TRANSCRIPT_TEXT
    assert "錄音長度 12.5 秒" in page_text(at) and "large-v3-turbo" in page_text(at)
    assert not at.chat_input and not at.audio_input
    assert not any("跳過這題" in b.label for b in at.button)
    assert {"✅ 確認送出", "🔄 重錄"} <= {b.label for b in at.button}
    assert len(env.llm_calls) == calls_before  # 轉文字在本機，沒有任何 API 呼叫
    assert at.session_state["sess"].calls == 1  # 只有出題那一次，不含轉文字

    editor.set_value(EDITED_TEXT).run()
    button(at, "確認送出").click().run()
    assert not at.exception, at.exception
    turn = at.session_state["sess"].turns[0]
    assert turn.answer == EDITED_TEXT and turn.score is not None  # 用修改後的文字走原本的評分
    assert env.llm_calls[calls_before:] == ["evaluator"]  # 轉文字之後只多了評分這一次呼叫
    assert at.session_state["sess"].calls == 2  # 出題 + 評分，語音沒有多算


def test_redo_drops_the_text_and_returns_to_waiting(env):
    at = start()
    record(at)
    button(at, "重錄").click().run()
    assert not at.exception
    assert at.audio_input and at.chat_input  # 回到等待中：可以錄音也可以打字
    assert not any("轉出的文字" in t.label for t in at.text_area)
    assert not at.session_state["sess"].turns[0].answer  # 沒有送出任何東西
    record(at)  # 再錄一次，錄音元件是乾淨的
    assert next(t for t in at.text_area if "轉出的文字" in t.label).value == TRANSCRIPT_TEXT


def test_blank_or_dont_know_voice_answers_are_skipped_like_typing(env):
    at = start()
    record(at)
    next(t for t in at.text_area if "轉出的文字" in t.label).set_value("不知道").run()
    button(at, "確認送出").click().run()
    turn = at.session_state["sess"].turns[0]
    assert turn.skipped and turn.score is None
    assert "evaluator" not in env.llm_calls  # 沒有呼叫評分


def test_empty_transcript_shows_the_notice_and_returns_to_waiting(env):
    env.result = stt.Transcription("", 1.5, 0.0, 0.8)
    at = start()
    record(at)
    assert "沒有聽到內容，請重錄或改用打字" in page_text(at)
    assert at.audio_input and at.chat_input and not any("轉出的文字" in t.label for t in at.text_area)
    assert not at.exception


def test_the_confirmation_text_does_not_carry_over_between_recordings(env):
    at = start()
    record(at)
    next(t for t in at.text_area if "轉出的文字" in t.label).set_value("我改過的字").run()
    button(at, "重錄").click().run()
    env.result = stt.Transcription("第二次的內容", 5.0, 4.0, 2.0)
    record(at)
    assert next(t for t in at.text_area if "轉出的文字" in t.label).value == "第二次的內容"


# ---------- 失敗：退回打字 ----------


def test_transcribe_failure_falls_back_to_typing_with_a_one_line_notice(env):
    env.transcribe_error = RuntimeError("這句話是使用者說的內容，不可以出現在畫面上")
    at = start()
    record(at)
    assert not at.exception
    text = page_text(at)
    assert "只能打字" in text and "RuntimeError" in text
    assert "不可以出現在畫面上" not in text  # 錯誤訊息不含內容
    assert not at.audio_input and at.chat_input  # 錄音元件不再出現，但打字照常
    at.chat_input[0].set_value("打字的回答").run()
    assert at.session_state["sess"].turns[0].answer == "打字的回答"


def test_model_load_failure_falls_back_to_typing(env):
    env.load_error = OSError("下載失敗")
    at = start()
    record(at)
    assert not at.exception
    assert "只能打字" in page_text(at) and "OSError" in page_text(at) and "下載失敗" not in page_text(at)
    assert at.chat_input and not at.audio_input
    assert env.transcribed == 0


def test_missing_faster_whisper_means_typing_only_from_the_start(env, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "faster_whisper" else real(name, *a))
    at = start()
    assert not at.exception
    assert not at.audio_input and at.chat_input
    assert "沒有安裝" in page_text(at) and "只能打字" in page_text(at)


def test_import_error_while_loading_also_says_not_installed(env):
    env.load_error = ModuleNotFoundError("No module named 'faster_whisper'")
    at = start()
    record(at)
    assert "沒有安裝" in page_text(at) and at.chat_input and not at.exception


# ---------- 設定 ----------


def advanced(at, label):
    return next(w for group in (at.toggle, at.selectbox) for w in group if w.label == label)


def test_settings_have_a_voice_toggle_and_a_model_choice_with_the_right_defaults(env):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    toggle, model = advanced(at, "語音作答"), advanced(at, "語音模型")
    assert toggle.value is True and model.value == "large-v3-turbo"
    assert model.options == ["large-v3-turbo（較準確，預設）", "small（較快）"]


def test_the_chosen_model_is_the_one_that_gets_loaded(env):
    at = start(setup=lambda a: advanced(a, "語音模型").set_value("small"))
    record(at)
    assert env.loaded == ["small"]
    assert "模型 small" in page_text(at)


def test_the_default_model_is_large_v3_turbo(env):
    record(start())
    assert env.loaded == ["large-v3-turbo"]


def test_the_model_is_loaded_once_for_the_whole_app(env):
    at = start()
    record(at)
    button(at, "重錄").click().run()
    record(at)
    assert env.loaded == ["large-v3-turbo"] and env.transcribed == 2


def test_turning_voice_off_hides_the_zone_entirely(env):
    at = start(setup=lambda a: advanced(a, "語音作答").set_value(False))
    assert not at.audio_input and at.chat_input
    assert "語音作答" not in page_text(at)  # 整個區塊都不出現
    assert env.loaded == []


# ---------- 自我介紹 ----------


def test_intro_can_also_be_answered_by_voice(env):
    at = start(intro=True)
    assert at.audio_input and any("你的自我介紹" in t.label for t in at.text_area)
    record(at)
    assert not any("你的自我介紹" in t.label for t in at.text_area)  # 確認中：原本的輸入框隱藏
    next(t for t in at.text_area if "轉出的文字" in t.label).set_value(EDITED_TEXT).run()
    button(at, "確認送出").click().run()
    assert at.session_state["sess"].turns[0].is_intro and at.session_state["sess"].turns[0].answer == EDITED_TEXT


# ---------- 紀錄與隱私 ----------


ALLOWED = {"time", "agent", "session_id", "event", "turn_index", *voice.VOICE_TRACE_KEYS}


def test_voice_answers_are_traced_with_numbers_and_codes_only(env):
    at = start()
    record(at)
    next(t for t in at.text_area if "轉出的文字" in t.label).set_value(EDITED_TEXT).run()
    button(at, "確認送出").click().run()
    (rec,) = answer_records(env)
    assert set(rec) == ALLOWED
    assert rec["input_mode"] == "voice" and rec["stt_model"] == "large-v3-turbo"
    assert (rec["audio_seconds"], rec["speech_seconds"], rec["stt_seconds"]) == (12.5, 10.0, 7.5)
    assert rec["transcribed_chars"] == len(TRANSCRIPT_TEXT) and rec["submitted_chars"] == len(EDITED_TEXT)
    assert rec["edited_chars"] == voice.edit_chars(TRANSCRIPT_TEXT, EDITED_TEXT) > 0
    raw = env.trace.read_text(encoding="utf-8")
    for secret in (TRANSCRIPT_TEXT, EDITED_TEXT, "客戶端", "SYN"):
        assert secret not in raw  # 轉出的文字與送出的文字都不寫進紀錄


def test_typed_answers_are_traced_with_just_the_input_mode(env):
    at = start()
    at.chat_input[0].set_value("打字的回答").run()
    (rec,) = answer_records(env)
    assert set(rec) == {"time", "agent", "session_id", "event", "turn_index", "input_mode"}
    assert rec["input_mode"] == "typed"
    assert "打字的回答" not in env.trace.read_text(encoding="utf-8")


def test_every_voice_trace_value_is_a_number_or_a_short_code(env):
    at = start()
    record(at)
    button(at, "確認送出").click().run()
    (rec,) = answer_records(env)
    for k, v in rec.items():
        if k in ("time", "agent", "session_id", "event"):
            continue
        assert isinstance(v, (int, float)) or (isinstance(v, str) and len(v) <= 20), (k, v)


def test_the_sidebar_shows_one_line_with_lengths_and_model_but_no_content(env):
    at = start()
    assert not any("語音轉文字" in c.value for c in at.sidebar.caption)
    record(at)
    lines = [c.value for c in at.sidebar.caption if "語音轉文字" in c.value]
    assert len(lines) == 1 and "錄音 12.5 秒，轉換 7.5 秒，模型 large-v3-turbo" in lines[0]
    assert "客戶端" not in lines[0] and "SYN" not in lines[0]


def test_audio_is_never_kept_in_session_state_after_transcription(env):
    at = start()
    record(at)
    state = at.session_state["voice"]
    assert state.audio is None  # 轉完就丟
    stored = [k for k, v in at.session_state.items() if isinstance(v, (bytes, bytearray)) and len(v) > 1000]
    assert not stored  # session_state 裡沒有任何大塊的位元組（錄音）


# ---------- 自我介紹：實際錄音長度與語速 ----------


def markdown_html(at):
    return "\n".join(str(m.value) for m in at.markdown)


def intro_confirming(env, audio=95.0, speech=80.0, text="字" * 90):
    env.result = stt.Transcription(text, audio, speech, 7.5)
    at = start(intro=True)
    record(at)
    return at


def test_intro_confirmation_shows_the_real_recording_length_against_the_limit_and_the_real_rate(env):
    at = intro_confirming(env)
    text = page_text(at)
    assert "錄音 95 秒 / 上限 120 秒。" in text
    assert "你的語速約每秒 1.1 單位（目前估計值設定為每秒 4.5）。" in text  # 90 單位 ÷ 80 秒說話
    assert "預估約" not in text  # 語音作答不用估計


def test_intro_rate_follows_the_edited_text(env):
    at = intro_confirming(env)
    next(t for t in at.text_area if "轉出的文字" in t.label).set_value("字" * 40).run()
    assert "你的語速約每秒 0.5 單位" in page_text(at)  # 40 ÷ 80


def test_intro_over_the_limit_reuses_the_over_limit_wording(env):
    at = intro_confirming(env, audio=134.0, speech=120.0)
    assert "錄音 134 秒 / 上限 120 秒，超過時限 120 秒 14 秒。" in page_text(at)


def test_typed_intro_keeps_the_estimate(env):
    at = start(intro=True)
    next(t for t in at.text_area if "你的自我介紹" in t.label).set_value("字" * 90).run()
    assert "預估約 20 秒" in page_text(at)  # 打字：維持原本的估計
    assert "上限 120 秒。" not in page_text(at)  # 沒有「錄音 N 秒 / 上限」那一行


def test_a_normal_question_keeps_the_plain_confirmation_caption(env):
    at = start()
    record(at)
    assert "錄音長度 12.5 秒" in page_text(at) and "/ 上限" not in page_text(at)


# ---------- 結果頁 ----------


def to_result(at):
    at.session_state["stage"] = "result"
    at.run()
    assert not at.exception, at.exception
    return at


def answer_by_voice(at, edited="修改過的文字"):
    record(at)
    next(t for t in at.text_area if "轉出的文字" in t.label).set_value(edited).run()
    button(at, "確認送出").click().run()
    assert not at.exception, at.exception


def test_result_page_labels_every_score_card_with_its_input_mode_including_followups(env):
    at = start()
    answer_by_voice(at)
    at.session_state["sess"].followup_threshold = 6  # 讓這題的評分低於門檻，觸發追問
    at.run()
    button(at, "接受追問").click().run()
    at.chat_input[0].set_value("追問用打字回答").run()
    to_result(at)
    html = markdown_html(at)
    assert html.count('<span class="pill">語音作答</span>') == 1 and html.count('<span class="pill">打字作答</span>') == 1
    assert [t.input_mode for t in at.session_state["sess"].turns] == ["voice", "typed"]


def test_result_page_stats_line_comes_from_the_session_turns(env):
    at = start()
    answer_by_voice(at, edited=EDITED_TEXT)
    expected = voice.edit_chars(TRANSCRIPT_TEXT, EDITED_TEXT)
    to_result(at)
    captions = [c.value for c in at.caption]
    assert f"🎙️ 語音作答 1 題，平均每題修改 {expected:g} 字" in captions
    assert not env.trace.read_text(encoding="utf-8").count("語音作答")  # 不是從紀錄檔讀的，紀錄裡也沒有這種文字


def test_result_page_hides_the_stats_line_without_voice_answers(env):
    at = start()
    at.chat_input[0].set_value("打字的回答").run()
    to_result(at)
    assert not any("語音作答" in c.value for c in at.caption)
    assert '<span class="pill">打字作答</span>' in markdown_html(at)


def test_result_page_intro_shows_the_real_recording_length_and_rate(env):
    at = intro_confirming(env)
    button(at, "確認送出").click().run()
    to_result(at)
    captions = [c.value for c in at.caption]
    assert "錄音 95 秒 / 上限 120 秒。" in captions
    assert "你的語速約每秒 1.1 單位（目前估計值設定為每秒 4.5）。" in captions


def test_simulation_mode_result_page_also_labels_the_cards(env):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(t for t in at.toggle if "固定自我介紹" in t.label).set_value(False)
    at.run()  # 模擬模式維持預設（開啟）
    next(b for b in at.button if "開始面試" in b.label).click().run()
    answer_by_voice(at)
    to_result(at)
    assert '<span class="pill">語音作答</span>' in markdown_html(at)


def test_the_scorer_is_told_the_input_mode_in_the_app_flow(env, monkeypatch):
    seen = []
    original = llm.ask

    def spy(agent, model_cls, system, user, **kwargs):
        if agent == "evaluator":
            seen.append(user)
        return original(agent, model_cls, system, user, **kwargs)

    monkeypatch.setattr(llm, "ask", spy)
    at = start()
    answer_by_voice(at)
    assert len(seen) == 1 and "input_mode：voice" in seen[0]
