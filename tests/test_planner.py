"""規劃器、錨點、出題與追問的測試。全部用替身取代 llm.ask，不呼叫 API。"""
from collections import Counter

import numpy as np
import pytest

from interview_agent import config, interviewer, llm, planner, profiles
from interview_agent.kb import Chunk
from interview_agent.models import Question, Score
from interview_agent.session import BudgetExceeded, InterviewSession


def bp(**weights):
    return [profiles.BlueprintItem(kind=k, label=k, weight=w) for k, w in weights.items()]


NCU = bp(portfolio=40, research_plan=30, advisor_fit=20, general=10)


# ---------- 配額與洗牌 ----------


def test_ten_questions_split_4_3_2_1():
    counts = Counter(planner.plan_session(NCU, 10, seed=1))
    assert counts == {"portfolio": 4, "research_plan": 3, "advisor_fit": 2, "general": 1}


def test_six_questions_split_2_2_1_1():
    counts = Counter(planner.plan_session(NCU, 6, seed=1))
    assert counts == {"portfolio": 2, "research_plan": 2, "advisor_fit": 1, "general": 1}


@pytest.mark.parametrize("seed", range(20))
def test_quota_is_exact_for_every_seed(seed):
    assert Counter(planner.plan_session(NCU, 10, seed)) == {
        "portfolio": 4, "research_plan": 3, "advisor_fit": 2, "general": 1,
    }


def test_same_seed_same_result_different_seed_different_result():
    assert planner.plan_session(NCU, 10, 7) == planner.plan_session(NCU, 10, 7)
    results = {tuple(planner.plan_session(NCU, 10, s)) for s in range(10)}
    assert len(results) > 1
    assert planner.plan_session(NCU, 10, 1) != planner.plan_session(NCU, 10, 2)


def test_no_adjacent_duplicates_when_avoidable():
    for seed in range(50):
        order = planner.plan_session(NCU, 10, seed)
        assert all(a != b for a, b in zip(order, order[1:])), (seed, order)
    # 3、2 兩類剛好可以隔開的情況，也一定隔得開
    for seed in range(50):
        order = planner.plan_session(bp(portfolio=3, general=2), 5, seed)
        assert order == ["portfolio", "general", "portfolio", "general", "portfolio"]


def test_adjacent_duplicates_are_accepted_when_unavoidable():
    order = planner.plan_session(bp(portfolio=3, general=1), 4, seed=0)
    assert Counter(order) == {"portfolio": 3, "general": 1}  # 3 比 1 隔不開，但配額照給


def test_fewer_questions_than_kinds_keeps_heaviest_kinds():
    order = planner.plan_session(NCU, 3, seed=0)
    assert sorted(order) == ["advisor_fit", "portfolio", "research_plan"]  # 比重最低的 general 被捨棄
    assert planner.plan_session(NCU, 1, seed=0) == ["portfolio"]
    assert sorted(planner.plan_session(NCU, 2, seed=0)) == ["portfolio", "research_plan"]


def test_total_always_equals_n_questions():
    for n in range(1, 13):
        assert len(planner.plan_session(NCU, n, seed=3)) == n


# 同權重、同題數、同種子，blueprint 項目的排列順序不可以影響結果
ORDER_CASES = [
    ({"portfolio": 30, "domain": 30, "problem_solving": 30, "general": 10}, 6),
    ({"portfolio": 40, "research_plan": 30, "advisor_fit": 20, "general": 10}, 10),
    ({"portfolio": 40, "research_plan": 30, "advisor_fit": 20, "general": 10}, 6),
    ({"portfolio": 25, "domain": 25, "problem_solving": 25, "general": 25}, 6),  # 餘數全部同分
    ({"portfolio": 1, "domain": 1, "general": 1}, 2),  # 題數少於類別數，且比重同分
    ({"portfolio": 1, "research_plan": 1, "advisor_fit": 1, "domain": 1, "problem_solving": 1, "general": 1}, 4),
]


@pytest.mark.parametrize("weights,n", ORDER_CASES)
def test_blueprint_order_does_not_change_the_plan(weights, n):
    forward = bp(**weights)
    backward = bp(**dict(reversed(list(weights.items()))))
    assert planner.allocate_counts(forward, n) == planner.allocate_counts(backward, n)
    for seed in range(10):
        assert planner.plan_session(forward, n, seed) == planner.plan_session(backward, n, seed), seed


# ---------- 錨點 ----------


def test_pool_anchor_never_repeats_until_pool_is_used_up_then_cycles():
    pool = ["甲", "乙", "丙"]
    used: list[str] = []
    picks = []
    for _ in range(3):
        item, recycled = planner.pick_pool_anchor(pool, used, seed=5, kind="domain")
        assert not recycled
        used.append(item)
        picks.append(item)
    assert sorted(picks) == sorted(pool)  # 三題三個不同項目
    item, recycled = planner.pick_pool_anchor(pool, used, seed=5, kind="domain")
    used.append(item)
    assert recycled and item == picks[0]  # 用完後從頭循環，順序一樣


def test_pool_order_depends_on_seed_but_is_reproducible():
    pool = [f"主題{i}" for i in range(8)]

    def order(seed):
        used = []
        for _ in pool:
            used.append(planner.pick_pool_anchor(pool, used, seed, "domain")[0])
        return used

    assert order(1) == order(1)
    assert order(1) != order(2)


def make_chunks(n=5):
    return [Chunk(f"doc#{i}", "doc.md", f"標題{i}", f"標題{i}\n內容{i}", "v") for i in range(n)]


def ranked(chunks, order):
    return [(chunks[i], 1.0 - 0.1 * r) for r, i in enumerate(order)]


def test_retrieval_anchor_skips_used_chunks():
    chunks = make_chunks()
    state = planner.AnchorState()
    search = lambda q: ranked(chunks, [0, 1, 2, 3, 4])
    first = planner.choose_anchor("portfolio", state=state, seed=0, search_fn=search)
    second = planner.choose_anchor("research_plan", state=state, seed=0, search_fn=search)
    assert first.primary_chunk_id == "doc#0"
    assert second.primary_chunk_id == "doc#1"  # 排除用過的 doc#0
    assert len(first.hits) == 3


def test_retrieval_anchor_cycles_when_every_chunk_was_used():
    chunks = make_chunks(2)
    state = planner.AnchorState(used_chunk_ids={"doc#0", "doc#1"})
    anchor = planner.choose_anchor(
        "portfolio", state=state, seed=0, search_fn=lambda q: ranked(chunks, [1, 0])
    )
    assert anchor.primary_chunk_id == "doc#1" and "循環" in anchor.note


def test_anchor_falls_back_to_general_when_source_is_missing():
    state = planner.AnchorState()
    pools = profiles.Pools(general_prompts=["自我介紹"])
    for kind in ("portfolio", "research_plan", "advisor_fit", "domain"):
        anchor = planner.choose_anchor(kind, state=state, seed=0, pools=pools)
        assert anchor.kind == "general" and anchor.planned_kind == kind and anchor.note


def test_advisor_anchor_uses_the_text_the_user_filled_in():
    anchor = planner.choose_anchor(
        "advisor_fit", state=planner.AnchorState(), seed=0, advisor_text="  王教授的語言模型研究室 "
    )
    assert anchor.kind == "advisor_fit" and anchor.text == "王教授的語言模型研究室"


# ---------- 出題 ----------


PERSONA = profiles.Persona(name="面試教授", tone="自然", followup_depth=1)


class FakeLLM:
    """替身 llm.ask：依 model_cls 回傳預先排好的結果，並記錄每次收到的輸入。"""

    def __init__(self, question=None, scores=()):
        self.question = question
        self.scores = list(scores)
        self.calls: list[dict] = []

    def __call__(self, agent, model_cls, system, user, **kwargs):
        self.calls.append({"agent": agent, "system": system, "user": user, **kwargs})
        if model_cls is Question:
            q = self.question or Question(
                question=f"第 {len(self.calls)} 次的題目", cited_chunk_ids=[], is_general=True, reason="x"
            )
            return q.model_copy(deep=True)
        return self.scores.pop(0)


def score(value: int) -> Score:
    return Score(
        specificity=value, relevance=value, structure=value, reason="r", evidence_chunk_ids=[], suggestion="s"
    )


@pytest.fixture
def patch_llm(monkeypatch):
    def install(fake):
        monkeypatch.setattr(llm, "ask", fake)
        return fake

    return install


def test_invalid_citation_marks_question_as_general(patch_llm):
    chunks = make_chunks(3)
    anchor = planner.choose_anchor(
        "portfolio", state=planner.AnchorState(), seed=0, search_fn=lambda q: ranked(chunks, [0, 1, 2])
    )
    fake = patch_llm(
        FakeLLM(Question(question="Q", cited_chunk_ids=["doc#99"], is_general=False, reason="x"))
    )
    pq = interviewer.ask_planned_question(
        "portfolio", anchor, PERSONA, [], log_text=False, trace_file=None
    )
    assert pq.question.is_general and pq.question.cited_chunk_ids == []
    assert pq.check["ok"] is False and pq.check["invalid_ids"] == ["doc#99"]
    assert pq.kind == "general" and pq.planned_kind == "portfolio"  # 實際類別降級，規劃類別保留
    assert "已決定" in fake.calls[0]["user"] and "[doc#0]" in fake.calls[0]["user"]


def test_valid_citation_is_kept(patch_llm):
    chunks = make_chunks(3)
    anchor = planner.choose_anchor(
        "portfolio", state=planner.AnchorState(), seed=0, search_fn=lambda q: ranked(chunks, [0, 1, 2])
    )
    patch_llm(FakeLLM(Question(question="Q", cited_chunk_ids=["doc#1", "x#1"], is_general=False, reason="x")))
    pq = interviewer.ask_planned_question("portfolio", anchor, PERSONA, [], trace_file=None, log_text=False)
    assert pq.kind == "portfolio" and pq.question.cited_chunk_ids == ["doc#1"] and not pq.question.is_general


def test_pool_question_uses_the_assigned_anchor_and_needs_no_citation(patch_llm):
    state = planner.AnchorState()
    pools = profiles.Pools(domain_topics=["作業系統"])
    anchor = planner.choose_anchor("domain", state=state, seed=0, pools=pools)
    # 就算模型亂填引用，pool 類別也不採用
    fake = patch_llm(FakeLLM(Question(question="Q", cited_chunk_ids=["doc#1"], is_general=False, reason="x")))
    pq = interviewer.ask_planned_question("domain", anchor, PERSONA, ["舊題"], trace_file=None, log_text=False)
    assert pq.anchor.text == "作業系統" and pq.kind == "domain" and pq.check is None
    assert pq.question.cited_chunk_ids == []
    assert "作業系統" in fake.calls[0]["user"] and "舊題" in fake.calls[0]["user"]
    assert "不可以自己換主題" in fake.calls[0]["system"]  # 使用的是規劃版 prompt


def test_ask_planned_question_forwards_privacy_options(patch_llm):
    anchor = planner.choose_anchor("general", state=planner.AnchorState(), seed=0)
    fake = patch_llm(FakeLLM())
    interviewer.ask_planned_question("general", anchor, PERSONA, [], log_text=False, trace_file=None)
    assert fake.calls[0]["log_text"] is False


# ---------- 流程：追問只在低分時、最多一次；預算上限 ----------


def fake_embed(texts):
    vecs = np.zeros((len(texts), 16), dtype=np.float32)
    for row, text in enumerate(texts):
        for ch in text:
            vecs[row, ord(ch) % 16] += 1
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def make_session(followup_depth=1, n=3, **kwargs):
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=followup_depth),
        blueprint=bp(domain=1, general=1),
        pools=profiles.Pools(domain_topics=["資料結構", "演算法"], general_prompts=["自我介紹"]),
    )
    return InterviewSession(profile, n, seed=0, trace_file=None, embed_fn=fake_embed, **kwargs)


def test_followup_only_when_score_is_below_threshold(patch_llm):
    patch_llm(FakeLLM(scores=[score(4)]))
    s = make_session()
    s.ask_next()
    s.submit_answer("一個不錯的回答")
    assert s.current.score.average() == 4 and not s.wants_followup
    with pytest.raises(RuntimeError):
        s.ask_followup()


def test_followup_threshold_boundary(patch_llm):
    patch_llm(FakeLLM(scores=[Score(specificity=4, relevance=3, structure=4, reason="r", evidence_chunk_ids=[], suggestion="s")]))
    s = make_session()
    s.ask_next()
    s.submit_answer("回答")  # 平均 3.67，高於 3.5
    assert not s.wants_followup


def test_followup_happens_at_most_once_and_keeps_kind_and_anchor(patch_llm):
    fake = patch_llm(FakeLLM(scores=[score(2), score(1)]))
    s = make_session()
    first = s.ask_next()
    s.submit_answer("很短的回答")
    assert s.wants_followup
    follow = s.ask_followup()
    assert follow.is_followup and follow.index == first.index
    assert follow.planned.kind == first.planned.kind
    assert follow.planned.anchor.text == first.planned.anchor.text
    assert "很短的回答" in fake.calls[-1]["user"]  # 追問根據使用者的回答
    s.submit_answer("還是很短")
    assert s.current.score.average() == 1
    assert not s.wants_followup  # 追問的分數再低，也不會有第二次追問
    with pytest.raises(RuntimeError):
        s.ask_followup()
    assert len(s.main_turns) == 1 and len(s.turns) == 2


def test_no_followup_when_persona_disallows_it(patch_llm):
    patch_llm(FakeLLM(scores=[score(1)]))
    s = make_session(followup_depth=0)
    s.ask_next()
    s.submit_answer("很短")
    assert not s.wants_followup


def test_blank_answer_is_skipped_without_calling_the_model(patch_llm):
    fake = patch_llm(FakeLLM())
    s = make_session()
    s.ask_next()
    s.submit_answer("不知道")
    assert s.current.skipped and not s.wants_followup
    assert [c["agent"] for c in fake.calls] == ["interviewer"]  # 只有出題呼叫，沒有評分


def test_each_transition_calls_the_model_exactly_once(patch_llm):
    fake = patch_llm(FakeLLM(scores=[score(5), score(5), score(5)]))
    s = make_session(n=3)
    for _ in range(3):
        s.ask_next()
        s.submit_answer("好的回答")
    assert s.finished
    assert [c["agent"] for c in fake.calls] == ["interviewer", "evaluator"] * 3
    assert s.calls == 6


def test_api_budget_stops_further_calls(patch_llm):
    fake = patch_llm(FakeLLM(scores=[score(5)] * 5))
    s = make_session(n=5, max_calls=3)
    s.ask_next()
    s.submit_answer("回答")
    s.ask_next()  # 第 3 次呼叫
    with pytest.raises(BudgetExceeded):
        s.submit_answer("回答")
    assert len(fake.calls) == 3  # 超過上限的那次沒有真的送出
    assert s.calls == 3


def test_failed_question_call_restores_the_anchor(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("API 失敗")

    monkeypatch.setattr(llm, "ask", boom)
    s = make_session(n=2)
    with pytest.raises(RuntimeError):
        s.ask_next()
    assert s.anchor_state.used_pool == {}  # 失敗的那次不算用過錨點
    assert s.turns == []


def test_actual_distribution_matches_plan_when_sources_exist(patch_llm):
    patch_llm(FakeLLM(scores=[score(5)] * 6))
    s = make_session(n=6)
    for _ in range(6):
        s.ask_next()
        s.submit_answer("好的回答")
    assert s.planned_counts == s.actual_counts() == {"domain": 3, "general": 3}
    assert s.average() == 5
    assert "第 1 題" in s.export_markdown() and s.export()["turns"][0]["score"]["average"] == 5


def test_constants_match_the_brief():
    assert config.MAX_API_CALLS_PER_SESSION == 40
    assert config.FOLLOWUP_THRESHOLD == 3.5
