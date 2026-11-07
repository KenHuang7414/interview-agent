"""不需要 API 的測試。執行：uv run python -m pytest tests/test_offline.py"""
from interview_agent import evaluator, interviewer, kb
from interview_agent.models import Question


def make_q(ids, general=False):
    return Question(question="測試", cited_chunk_ids=ids, is_general=general, reason="x")


def test_citation_check_accepts_valid_ids():
    check = interviewer.check_citations(make_q(["portfolio#1"]), {"portfolio#1", "portfolio#2"})
    assert check["ok"] and check["kept_ids"] == ["portfolio#1"]


def test_citation_check_rejects_unknown_id():
    check = interviewer.check_citations(make_q(["portfolio#9"]), {"portfolio#1"})
    assert not check["ok"]
    assert check["invalid_ids"] == ["portfolio#9"]
    assert check["kept_ids"] == []


def test_general_question_without_ids_is_ok():
    assert interviewer.check_citations(make_q([], general=True), {"portfolio#1"})["ok"]


def test_claiming_basis_without_citing_is_not_ok():
    assert not interviewer.check_citations(make_q([], general=False), {"portfolio#1"})["ok"]


def test_blank_answers_are_not_scored():
    for answer in ["", "   ", "不知道", "不知道。", "Pass"]:
        assert evaluator.is_blank_answer(answer)
    assert not evaluator.is_blank_answer("我負責後端的資料庫設計")


def test_sample_portfolio_is_split_by_heading():
    chunks = kb.load_chunks()
    assert len(chunks) == 5
    assert all(c.version for c in chunks)
