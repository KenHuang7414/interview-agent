"""語音作答的後續：自我介紹的實際錄音長度與語速、評分的 input_mode、結果頁統計、匯出。全部不呼叫 API。"""
import json
import re
from pathlib import Path

import pytest

from interview_agent import evaluator, llm, profiles, timing
from interview_agent.models import Question, Score
from interview_agent.session import InterviewSession, format_voice_stats, voice_export, voice_stats

ROOT = Path(__file__).resolve().parent.parent
EVALUATOR_PROMPT = (ROOT / "prompts" / "evaluator.md").read_text(encoding="utf-8")


class SpyLLM:
    def __init__(self, score_value=5):
        self.calls, self.users = [], []
        self.score_value = score_value

    def __call__(self, agent, model_cls, system, user, **kwargs):
        self.calls.append(agent)
        if model_cls is Score:
            self.users.append(user)
            v = self.score_value
            return Score(specificity=v, relevance=v, structure=v, reason="r", evidence_chunk_ids=[], suggestion="s")
        return Question(question=f"第 {len(self.calls)} 次的題目", cited_chunk_ids=[], is_general=True, reason="r")


def make_session(n=2, **kwargs):
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=1),
        blueprint=[profiles.BlueprintItem(kind="general", label="g", weight=1)],
    )
    return InterviewSession(profile, n, seed=0, trace_file=None, intro=True, **kwargs)


def voice_info(audio=95.0, speech=80.0, edited=3, transcribed=50, submitted=52):
    return {"audio_seconds": audio, "speech_seconds": speech, "stt_seconds": 40.0, "stt_model": "large-v3-turbo",
            "transcribed_chars": transcribed, "submitted_chars": submitted, "edited_chars": edited}


# ---------- timing：實際錄音長度與語速 ----------


def test_recording_length_against_the_limit():
    assert timing.describe_recording(95.0, 120) == "錄音 95 秒 / 上限 120 秒。"
    assert timing.describe_recording(120.0, 120) == "錄音 120 秒 / 上限 120 秒。"
    assert timing.describe_recording(134.4, 120) == "錄音 134 秒 / 上限 120 秒，超過時限 120 秒 14 秒。"  # 沿用原本的說法


def test_measured_rate_uses_the_same_unit_rule_as_the_estimate():
    text = "我是學生" * 10 + "Python and Streamlit"  # 40 個中文字 + 3 個英文單字 × 2
    assert timing.count_units(text) == 46
    assert timing.measured_rate(text, 10.0) == pytest.approx(4.6)  # 單位數 ÷ 說話秒數
    assert timing.measured_rate("，。 ！", 10.0) is None  # 標點與空白不計 → 沒有內容
    assert timing.measured_rate("我是學生", 0.0) is None  # 沒有說話的秒數


def test_rate_message_shows_the_measured_and_the_configured_rate():
    text = "字" * 90
    assert timing.describe_rate(text, 20.0, 4.5) == "你的語速約每秒 4.5 單位（目前估計值設定為每秒 4.5）。"
    assert timing.describe_rate(text, 18.0, 4.0) == "你的語速約每秒 5.0 單位（目前估計值設定為每秒 4）。"
    assert timing.describe_rate("", 10.0) is None


def test_typed_estimate_is_unchanged():
    assert timing.describe("字" * 90, 4.5, 120).message == "預估約 20 秒，不足時限 120 秒 100 秒（這只是估計）。"


# ---------- evaluator：input_mode ----------


def test_the_evaluator_gets_input_mode_in_its_data(monkeypatch):
    spy = SpyLLM()
    monkeypatch.setattr(llm, "ask", spy)
    q = Question(question="介紹自己", cited_chunk_ids=[], is_general=True, reason="r")
    evaluator.evaluate(q, "我的回答", {})
    evaluator.evaluate(q, "我的回答", {}, input_mode="voice")
    assert "input_mode：typed" in spy.users[0] and "input_mode：voice" in spy.users[1]
    assert spy.users[1].endswith("面試者的回答：\n我的回答")  # 回答本身仍在最後，沒有被改動


def test_the_evaluator_rejects_an_unknown_input_mode(monkeypatch):
    monkeypatch.setattr(llm, "ask", SpyLLM())
    q = Question(question="q", cited_chunk_ids=[], is_general=True, reason="r")
    with pytest.raises(ValueError):
        evaluator.evaluate(q, "a", {}, input_mode="telepathy")


def test_the_prompt_has_the_voice_sentence_and_explains_input_mode():
    assert ("10. 回答可能來自語音轉文字，不要因為口語贅字（例如「嗯」「就是」）或明顯的同音錯字扣分；"
            "條理分看內容的組織，不看口語的流暢度。") in EVALUATOR_PROMPT
    rule11 = next(line for line in EVALUATOR_PROMPT.splitlines() if line.startswith("11. "))
    assert "input_mode" in rule11 and "typed" in rule11 and "voice" in rule11
    assert [int(n) for n in re.findall(r"^(\d+)\. ", EVALUATOR_PROMPT, flags=re.MULTILINE)] == list(range(1, 12))
    for kept in ("8. 專業知識題與解題方式題", "9. 建議欄不得要求補充回答中已經出現的內容。"):  # 前面的規則沒動
        assert kept in EVALUATOR_PROMPT


# ---------- session：每題記下作答方式與數字 ----------


def test_submit_answer_records_the_mode_and_forwards_it_to_the_scorer(monkeypatch):
    spy = SpyLLM()
    monkeypatch.setattr(llm, "ask", spy)
    s = make_session()
    s.begin_intro()
    s.submit_answer("我是同學", input_mode="voice", voice=voice_info())
    assert s.intro_turn.input_mode == "voice" and s.intro_turn.voice["audio_seconds"] == 95.0
    assert "input_mode：voice" in spy.users[0]
    s.ask_next()
    s.submit_answer("打字的回答")
    assert s.current.input_mode == "typed" and s.current.voice is None and "input_mode：typed" in spy.users[1]


def test_blank_voice_answers_are_still_skipped_without_calling_the_scorer(monkeypatch):
    spy = SpyLLM()
    monkeypatch.setattr(llm, "ask", spy)
    s = make_session()
    s.begin_intro()
    s.submit_answer("不知道", input_mode="voice", voice=voice_info())
    assert s.current.skipped and spy.users == [] and s.calls == 0


def test_voice_export_has_numbers_and_the_measured_rate_only(monkeypatch):
    monkeypatch.setattr(llm, "ask", SpyLLM())
    s = make_session()
    s.begin_intro()
    s.submit_answer("字" * 80, input_mode="voice", voice=voice_info(speech=20.0))
    exported = voice_export(s.intro_turn)
    assert exported["speech_rate"] == 4.0 and exported["audio_seconds"] == 95.0
    assert set(exported) == set(voice_info()) | {"speech_rate"}
    assert all(not isinstance(v, str) or k == "stt_model" for k, v in exported.items())  # 沒有任何文字內容
    s.ask_next()
    s.submit_answer("打字")
    assert voice_export(s.current) is None


# ---------- 統計：語音作答 N 題，平均每題修改 M 字 ----------


def test_voice_stats_come_from_the_turns_not_from_any_file(monkeypatch):
    monkeypatch.setattr(llm, "ask", SpyLLM())
    s = make_session(n=3)
    s.begin_intro()
    s.submit_answer("自我介紹", input_mode="voice", voice=voice_info(edited=2))
    s.ask_next()
    s.submit_answer("第一題", input_mode="voice", voice=voice_info(edited=5))
    s.ask_next()
    s.submit_answer("第二題")  # 打字：不算
    s.ask_next()
    s.submit_answer("不知道", input_mode="voice", voice=voice_info(edited=100))  # 跳過：不算
    assert voice_stats(s.turns) == (2, 3.5)
    assert format_voice_stats(voice_stats(s.turns)) == "語音作答 2 題，平均每題修改 3.5 字"


def test_no_voice_answers_means_no_stats_line():
    assert voice_stats([]) is None and format_voice_stats(None) is None


def test_whole_number_average_has_no_trailing_zero(monkeypatch):
    monkeypatch.setattr(llm, "ask", SpyLLM())
    s = make_session()
    s.begin_intro()
    s.submit_answer("自我介紹", input_mode="voice", voice=voice_info(edited=4))
    assert format_voice_stats(voice_stats(s.turns)) == "語音作答 1 題，平均每題修改 4 字"


# ---------- 匯出 ----------


def finished_session(monkeypatch, voice_intro=True):
    monkeypatch.setattr(llm, "ask", SpyLLM(score_value=2))
    s = make_session(n=2)
    s.begin_intro()
    if voice_intro:
        s.submit_answer("字" * 90, input_mode="voice", voice=voice_info(audio=95.0, speech=20.0, edited=3))
    else:
        s.submit_answer("字" * 90)
    s.ask_next()
    s.submit_answer("第一題的回答")
    s.ask_followup()
    s.submit_answer("追問的回答", input_mode="voice", voice=voice_info(edited=1))
    return s


def test_markdown_shows_the_input_mode_of_every_answered_turn_and_the_intro_numbers(monkeypatch):
    md = finished_session(monkeypatch).export_markdown()
    assert "- 語音作答 2 題，平均每題修改 2 字" in md
    assert md.count("- 作答方式：語音作答") == 2 and md.count("- 作答方式：打字作答") == 1
    assert "- 自我介紹錄音 95 秒，實際語速約每秒 4.5 單位" in md  # 90 單位 ÷ 20 秒
    intro_part, rest = md.split("## 第 1 題")[0], md.split("## 第 1 題")[1]
    assert "作答方式：語音作答" in intro_part and "自我介紹錄音" not in rest  # 錄音秒數只出現在自我介紹


def test_markdown_without_voice_answers_has_no_voice_lines(monkeypatch):
    monkeypatch.setattr(llm, "ask", SpyLLM())
    s = make_session()
    s.begin_intro()
    s.submit_answer("打字的自我介紹")
    md = s.export_markdown()
    assert "語音作答" not in md and "自我介紹錄音" not in md and "- 作答方式：打字作答" in md


def test_skipped_turns_have_no_input_mode_line(monkeypatch):
    monkeypatch.setattr(llm, "ask", SpyLLM())
    s = make_session()
    s.begin_intro()
    s.submit_answer("")
    assert "作答方式" not in s.export_markdown()


def test_json_export_has_input_mode_and_voice_numbers(monkeypatch):
    data = json.loads(finished_session(monkeypatch).export_json())
    intro, first, followup = data["turns"]
    assert intro["input_mode"] == "voice" and intro["voice"]["speech_rate"] == 4.5
    assert first["input_mode"] == "typed" and first["voice"] is None
    assert followup["input_mode"] == "voice"
