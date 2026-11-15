"""錨點引用統計、匯出欄位與 js_string 的測試。不呼叫 API。"""
import json
import re

import numpy as np
import pytest

from interview_agent import llm, profiles
from interview_agent.htmlutil import js_string
from interview_agent.interviewer import PlannedQuestion
from interview_agent.kb import Chunk
from interview_agent.models import Question, Score
from interview_agent.planner import Anchor
from interview_agent.session import (
    InterviewSession,
    Turn,
    anchor_cited,
    anchor_citation_stats,
    format_anchor_citation,
)


def make_turn(kind="portfolio", cited=None, followup=False, planned_kind=None, index=0):
    """cited 為 True／False 代表檢索類題目引用了／沒引用錨點；None 代表沒有做引用檢查。"""
    planned_kind = planned_kind or kind
    check = None if cited is None else {"ok": True, "invalid_ids": [], "kept_ids": [], "anchor_cited": cited}
    q = Question(question="題目", cited_chunk_ids=[], is_general=check is None, reason="r")
    pq = PlannedQuestion(q, kind, planned_kind, Anchor(kind, planned_kind, "錨點"), check, followup)
    return Turn(index, pq)


# ---------- 引用統計 ----------


def test_stats_when_every_retrieval_question_cites_the_anchor():
    turns = [make_turn("portfolio", True), make_turn("research_plan", True, index=1), make_turn("portfolio", True, index=2)]
    assert anchor_citation_stats(turns) == (3, 3)
    assert format_anchor_citation(3, 3) == "3 / 3 題"


def test_stats_when_only_some_cite_the_anchor():
    turns = [
        make_turn("portfolio", True),
        make_turn("research_plan", False, index=1),
        # 引用檢查沒過而降級成一般題：沒有引用錨點，但仍算在檢索類的總數裡
        make_turn("general", False, planned_kind="portfolio", index=2),
        make_turn("domain", None, index=3),  # 非檢索類不計入
    ]
    assert anchor_citation_stats(turns) == (1, 3)
    assert format_anchor_citation(1, 3) == "1 / 3 題"


def test_stats_without_any_retrieval_question_shows_a_dash():
    turns = [
        make_turn("domain", None),
        make_turn("general", None, planned_kind="portfolio", index=1),  # 沒有備審資料而改成一般題，沒有引用檢查
        make_turn("problem_solving", None, index=2),
    ]
    assert anchor_citation_stats(turns) == (0, 0)
    assert format_anchor_citation(0, 0) == "—"
    assert anchor_citation_stats([]) == (0, 0)


def test_stats_ignore_followups():
    turns = [make_turn("portfolio", True), make_turn("portfolio", False, followup=True)]
    assert anchor_citation_stats(turns) == (1, 1)
    assert anchor_cited(turns[1]) is False  # 追問自己的結果仍然看得到


# ---------- 用替身 LLM 走完整個 session，確認統計與匯出 ----------


def fake_embed(texts):
    vecs = np.zeros((len(texts), 16), dtype=np.float32)
    for row, text in enumerate(texts):
        for ch in text:
            vecs[row, ord(ch) % 16] += 1
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class CitingLLM:
    """依序決定每題引用「錨點段落」還是「其他段落」。段落 id 從送給模型的訊息裡解析。"""

    def __init__(self, behaviours):
        self.behaviours = list(behaviours)  # "anchor" / "other" / "none"

    def __call__(self, agent, model_cls, system, user, **kwargs):
        if model_cls is Score:
            return Score(specificity=5, relevance=5, structure=5, reason="r", evidence_chunk_ids=[], suggestion="s")
        ids = re.findall(r"^\[([^\]]+)\] ", user, flags=re.MULTILINE)
        behaviour = self.behaviours.pop(0)
        cited = {"anchor": ids[:1], "other": ids[1:2], "none": []}[behaviour]
        return Question(question="備審題", cited_chunk_ids=cited, is_general=not cited, reason="r")


def run_portfolio_session(monkeypatch, behaviours):
    monkeypatch.setattr(llm, "ask", CitingLLM(behaviours))
    chunks = [Chunk(f"doc#{i}", "doc.md", f"標題{i}", f"標題{i}\n內容{i}", "v") for i in range(4)]
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=0),
        blueprint=[profiles.BlueprintItem(kind="portfolio", label="備審資料", weight=1, hint="內容")],
    )
    s = InterviewSession(
        profile, len(behaviours), seed=0, chunks=chunks, vectors=fake_embed([c.text for c in chunks]),
        embed_fn=fake_embed, trace_file=None,
    )
    for _ in behaviours:
        s.ask_next()
        s.submit_answer("很好的回答")
    return s


def test_session_counts_anchor_citations_and_exports_them(monkeypatch):
    s = run_portfolio_session(monkeypatch, ["anchor", "other", "none", "anchor"])
    assert s.anchor_citation() == (2, 4)
    assert [t.planned.kind for t in s.main_turns] == ["portfolio", "portfolio", "general", "portfolio"]  # 第 3 題降級

    data = json.loads(s.export_json())
    assert data["anchor_citation"] == {"cited": 2, "total": 4}
    assert [t["anchor_cited"] for t in data["turns"]] == [True, False, False, True]
    assert "- 備審類題目引用錨點段落：2 / 4 題" in s.export_markdown()


def test_export_shows_dash_when_there_are_no_retrieval_questions(monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda agent, model_cls, system, user, **kw: (
        Question(question="Q", cited_chunk_ids=[], is_general=True, reason="r")
    ))
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=0),
        blueprint=[profiles.BlueprintItem(kind="general", label="一般題", weight=1)],
    )
    s = InterviewSession(profile, 2, seed=0, trace_file=None)
    for _ in range(2):
        s.ask_next()
        s.submit_answer("不知道")
    assert s.anchor_citation() == (0, 0)
    assert json.loads(s.export_json())["anchor_citation"] == {"cited": 0, "total": 0}
    assert "- 備審類題目引用錨點段落：—" in s.export_markdown()
    assert all(t["anchor_cited"] is None for t in json.loads(s.export_json())["turns"])


def test_activity_panel_still_warns_when_the_anchor_is_not_cited(monkeypatch):
    s = run_portfolio_session(monkeypatch, ["other"])
    warnings = [e["text"] for e in s.events if e["tag"] == "check" and "沒有引用錨點段落" in e["text"]]
    assert len(warnings) == 1


# ---------- js_string：朗讀按鈕會把 LLM 輸出的題目嵌進 <script> ----------

TRICKY = [
    "<", ">", "&", '"', "'", "\\", "a\nb", "a\r\nb", "tab\there",
    "</script>", "</SCRIPT >", "<!-- x -->", "<script>alert(1)</script>",
    "\u2028\u2029", "中文題目：請說明 <b>粗體</b> & \"引號\"\n第二行", "",
]


@pytest.mark.parametrize("text", TRICKY)
def test_js_string_round_trips_through_a_json_parser(text):
    assert json.loads(js_string(text)) == text  # JSON 字串也是合法的 JavaScript 字串


@pytest.mark.parametrize("text", TRICKY)
def test_js_string_output_has_nothing_that_can_break_out_of_a_script_tag(text):
    out = js_string(text)
    assert out.startswith('"') and out.endswith('"')
    for raw in ("<", ">", "&", "\n", "\r", "\u2028", "\u2029"):
        assert raw not in out
    assert out.isascii()
    page = f"<script>const text = {out};</script>"
    assert page.lower().count("</script>") == 1  # 只有我們自己的結尾標籤


def test_js_string_specific_escapes():
    assert js_string('"') == '"\\""'
    assert js_string("a\nb") == '"a\\nb"'
    assert js_string("<") == '"\\u003c"'
    assert js_string(">") == '"\\u003e"'
    assert js_string("&") == '"\\u0026"'
    assert js_string("</script>") == '"\\u003c/script\\u003e"'
    assert js_string("\\") == '"\\\\"'
