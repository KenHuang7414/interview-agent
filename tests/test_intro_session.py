"""A4：固定自我介紹開場（session 層）的測試。不呼叫 API。"""
import json

import pytest

from interview_agent import llm, profiles
from interview_agent.models import Question, Score
from interview_agent.session import INTRO_TEXT, BudgetExceeded, InterviewSession


class CountingLLM:
    def __init__(self, score_value=5):
        self.calls = []
        self.score_value = score_value

    def __call__(self, agent, model_cls, system, user, **kwargs):
        self.calls.append(agent)
        if model_cls is Score:
            v = self.score_value
            return Score(specificity=v, relevance=v, structure=v, reason="r", evidence_chunk_ids=[], suggestion="s")
        return Question(question=f"第 {len(self.calls)} 次的題目", cited_chunk_ids=[], is_general=True, reason="r")


def make_session(n=3, followup_depth=1, **kwargs):
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=followup_depth),
        blueprint=[profiles.BlueprintItem(kind="general", label="g", weight=1)],
    )
    return InterviewSession(profile, n, seed=0, trace_file=None, intro=True, **kwargs)


def test_intro_is_fixed_text_and_calls_no_model(monkeypatch):
    fake = CountingLLM()
    monkeypatch.setattr(llm, "ask", fake)
    s = make_session()
    turn = s.begin_intro()
    assert turn.is_intro and turn.planned.question.question == INTRO_TEXT == "請先做一個自我介紹。"
    assert fake.calls == [] and s.calls == 0  # 不呼叫 LLM 出題，也不算 API 次數


def test_intro_is_not_counted_in_questions_quota_or_counts(monkeypatch):
    monkeypatch.setattr(llm, "ask", CountingLLM())
    s = make_session(n=3)
    s.begin_intro()
    s.submit_answer("我是同學，喜歡寫程式。")
    assert s.main_turns == [] and s.n_questions == 3 and s.has_more_questions
    assert sum(s.planned_counts.values()) == 3 and "intro" not in s.planned_counts
    assert s.actual_counts() == {} and s.anchor_citation() == (0, 0)
    first = s.ask_next()  # 自我介紹之後的第一個正式題是第 1 題（index 0）
    assert first.index == 0 and not first.is_intro


def test_intro_is_scored_with_the_normal_scorer_but_kept_out_of_the_average(monkeypatch):
    fake = CountingLLM(score_value=1)
    monkeypatch.setattr(llm, "ask", fake)
    s = make_session(n=2)
    s.begin_intro()
    s.submit_answer("很短")
    assert fake.calls == ["evaluator"] and s.intro_turn.score.average() == 1  # 用現有評分標準評分
    assert s.average() is None  # 自我介紹不算進整體平均
    s.ask_next()
    s.submit_answer("好的回答")
    assert s.average() == 1.0 and len(s.main_turns) == 1  # 平均只算正式題


def test_intro_never_triggers_a_followup_even_with_a_low_score(monkeypatch):
    monkeypatch.setattr(llm, "ask", CountingLLM(score_value=1))
    s = make_session(followup_depth=1)
    s.begin_intro()
    s.submit_answer("很短")
    assert not s.wants_followup
    with pytest.raises(RuntimeError):
        s.ask_followup()
    s.ask_next()  # 直接可以出下一題
    s.submit_answer("很短")
    assert s.wants_followup  # 一般題照常追問


def test_blank_intro_is_skipped_without_scoring(monkeypatch):
    fake = CountingLLM()
    monkeypatch.setattr(llm, "ask", fake)
    s = make_session()
    s.begin_intro()
    s.submit_answer("不知道")
    assert s.intro_turn.skipped and fake.calls == []
    s.ask_next()


def test_intro_must_be_the_first_turn(monkeypatch):
    monkeypatch.setattr(llm, "ask", CountingLLM())
    s = make_session()
    s.begin_intro()
    with pytest.raises(RuntimeError):
        s.begin_intro()
    s2 = make_session()
    s2.ask_next()
    with pytest.raises(RuntimeError):
        s2.begin_intro()


def test_next_question_cannot_be_asked_before_the_intro_is_answered(monkeypatch):
    monkeypatch.setattr(llm, "ask", CountingLLM())
    s = make_session()
    s.begin_intro()
    with pytest.raises(RuntimeError):
        s.ask_next()


def test_intro_scoring_counts_toward_the_api_budget(monkeypatch):
    monkeypatch.setattr(llm, "ask", CountingLLM())
    s = make_session(max_calls=1)
    s.begin_intro()
    s.submit_answer("我的自我介紹")  # 第 1 次呼叫
    with pytest.raises(BudgetExceeded):
        s.ask_next()


def test_export_lists_the_intro_separately(monkeypatch):
    monkeypatch.setattr(llm, "ask", CountingLLM(score_value=4))
    s = make_session(n=1)
    s.begin_intro()
    s.submit_answer("我是同學")
    s.ask_next()
    s.submit_answer("好的回答")
    data = json.loads(s.export_json())
    intro, first = data["turns"]
    assert intro["intro"] is True and intro["number"] is None and intro["score"]["average"] == 4
    assert first["intro"] is False and first["number"] == 1
    assert data["average"] == 4.0
    md = s.export_markdown()
    assert "自我介紹（不計入題數與整體平均）" in md and "第 1 題" in md


def test_activity_events_label_the_intro(monkeypatch):
    monkeypatch.setattr(llm, "ask", CountingLLM())
    s = make_session()
    s.begin_intro()
    s.submit_answer("我是同學")
    assert any("自我介紹評分" in e["text"] for e in s.events if e["tag"] == "score")
