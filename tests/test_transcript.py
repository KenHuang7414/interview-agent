"""A2：成績單抽取、驗證、排序、相關科目、快取與次數上限、固定專業題數、trace 隱私。

全部用替身取代 llm.ask（回傳 Pydantic 物件，等於替身 JSON），不呼叫真實 API。
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from interview_agent import llm, planner, profiles, transcript
from interview_agent.models import Question, Score
from interview_agent.session import InterviewSession
from interview_agent.transcript import (
    AttemptLimitReached,
    CourseRow,
    CourseLevel,
    RelevanceResult,
    Term,
    Transcript,
    TranscriptError,
    TranscriptStore,
)

# 測試用的課名（假的）。隱私測試會檢查它們不會出現在 trace、錯誤訊息或驗證警告裡。
NAMES = ["機器學習概論", "資料結構", "微積分", "體育(一)", "服務學習", "作業系統"]


def course(name, credits, grade, category="必", star=False, no="C000"):
    return CourseRow(category=category, course_no=no, name=name, credits=credits, grade=grade, star=star)


def term(label, courses, credits=None, average=None):
    return Term(label=label, courses=courses, printed_credits=credits, printed_average=average)


def two_terms():
    return Transcript(terms=[
        # 學分加總 3+2+1+0 = 6；加權平均 (80*3 + 90*2) / 5 = 84（P 與 0 學分不算）
        term("113-1", [course("機器學習概論", 3, "80"), course("資料結構", 2, "90", star=True),
                       course("服務學習", 1, "P", "通"), course("微積分", 0, "100")], credits=6, average=84.0),
        term("113-2", [course("作業系統", 3, "70", "選"), course("體育(一)", 1, "88", "體")], credits=4, average=74.5),
    ])


# ---------- 驗證 ----------


def test_consistent_transcript_has_no_issues():
    checks, issues = transcript.check_transcript(two_terms())
    assert issues == []
    assert [(c.credits_ok, c.average_ok) for c in checks] == [(True, True), (True, True)]
    assert checks[0].average_computed == pytest.approx(84.0)


def test_p_and_zero_credit_courses_are_excluded_from_the_weighted_average():
    t = Transcript(terms=[term("1", [course("甲", 2, "60"), course("乙", 2, "P"), course("丙", 0, "100")])])
    assert transcript.weighted_average(t.terms[0].courses) == pytest.approx(60.0)


def test_average_tolerance_is_point_one():
    def avg_ok(printed):
        t = Transcript(terms=[term("1", [course("甲", 3, "80"), course("乙", 2, "90")], average=printed)])
        return transcript.check_transcript(t)[0][0].average_ok

    assert avg_ok(84.0) and avg_ok(84.09) and avg_ok(83.91)
    assert not avg_ok(84.2) and not avg_ok(83.8)


def test_credit_sum_mismatch_is_reported_with_both_numbers_and_the_term():
    t = two_terms()
    t.terms[1].printed_credits = 5
    checks, issues = transcript.check_transcript(t)
    assert [i.kind for i in issues] == ["credits"]
    assert issues[0].term == "113-2" and "4" in issues[0].message and "5" in issues[0].message
    assert checks[1].credits_ok is False and checks[0].credits_ok is True


def test_average_mismatch_is_reported_and_does_not_block():
    t = two_terms()
    t.terms[0].printed_average = 80.0
    checks, issues = transcript.check_transcript(t)
    assert [i.kind for i in issues] == ["average"] and "84" in issues[0].message and "80" in issues[0].message
    assert checks[0].average_ok is False


def test_missing_printed_numbers_are_not_compared():
    t = Transcript(terms=[term("1", [course("甲", 3, "80")], credits=None, average=None)])
    checks, issues = transcript.check_transcript(t)
    assert issues == [] and (checks[0].credits_ok, checks[0].average_ok) == (None, None)


@pytest.mark.parametrize("credits,grade,expected", [
    (7, "80", 1), (-1, "80", 1), (3, "101", 1), (3, "-5", 1), (3, "abc", 1), (3, "", 1),
    (6, "100", 0), (0, "0", 0), (3, "P", 0), (3, "p", 0),
])
def test_field_ranges(credits, grade, expected):
    t = Transcript(terms=[term("1", [course("甲", credits, grade)])])
    _, issues = transcript.check_transcript(t)
    assert sum(1 for i in issues if i.kind == "range") == expected


def test_warnings_never_contain_course_names():
    t = two_terms()
    t.terms[0].printed_credits, t.terms[0].printed_average = 9, 50.0
    t.terms[1].courses[0].credits = 9
    _, issues = transcript.check_transcript(t)
    assert issues
    text = " ".join(i.message for i in issues)
    assert not any(name in text for name in NAMES)


# ---------- 排序、排除、相關科目 ----------


def test_sort_is_by_grade_ascending_with_p_and_missing_last_and_ties_by_term():
    t = Transcript(terms=[
        term("A", [course("甲", 3, "85"), course("乙", 3, "P"), course("丙", 3, "60")]),
        term("B", [course("丁", 3, "85"), course("戊", 3, ""), course("己", 3, "70")]),
    ])
    ordered = [r.name for r in transcript.sort_rows(transcript.rows(t))]
    assert ordered == ["丙", "己", "甲", "丁", "乙", "戊"]  # 60, 70, 85(A), 85(B), P, 空白（P 與空白依學期順序）


def test_excluded_category_marks_are_a_constant_and_default_to_ti_and_lao_only():
    assert transcript.EXCLUDED_CATEGORIES == frozenset({"體", "勞"})
    names = [r.name for r in transcript.candidate_rows(two_terms())]
    assert "體育(一)" not in names  # 體：預設排除
    assert names == ["機器學習概論", "資料結構", "服務學習", "微積分", "作業系統"]  # 通識（通）不再被規則排除


def tong_transcript():
    """通識（通）標記的課裡有技術課，另有體、勞，和一般的必修選修。"""
    return Transcript(terms=[term("113-1", [
        course("機器學習", 3, "90", "通"),
        course("Python 程式設計", 3, "88", "通"),
        course("大一英文", 2, "75", "通"),
        course("國文", 2, "80", "通"),
        course("體育(二)", 1, "85", "體"),
        course("勞作教育", 0, "P", "勞"),
        course("線性代數", 3, "70", "必"),
    ])])


def test_technical_courses_marked_tong_are_judged_instead_of_excluded():
    t = tong_transcript()
    names = [r.name for r in transcript.candidate_rows(t)]
    assert names == ["機器學習", "Python 程式設計", "大一英文", "國文", "線性代數"]  # 通識課全部進入判斷
    assert "體育(二)" not in names and "勞作教育" not in names  # 體、勞仍然被排除


def test_tong_courses_are_sent_to_the_relevance_call_but_ti_and_lao_are_not(monkeypatch):
    fake = RecordingLLM(relevance={1: "高", 2: "高", 3: "低", 4: "低", 5: "中"})  # 機器學習、Python 高；線性代數中；英文、國文低
    monkeypatch.setattr(llm, "ask", fake)
    t = tong_transcript()
    levels = transcript.find_relevant(t, "資訊工程")
    sent = fake.calls[0]["user"]
    for name in ("機器學習", "Python 程式設計", "大一英文", "國文", "線性代數"):
        assert name in sent
    assert "體育(二)" not in sent and "勞作教育" not in sent
    by_id = {r.id: r.name for r in transcript.rows(t)}
    named = {by_id[i]: lv for i, lv in levels.items()}
    assert named["機器學習"] == "高" and named["Python 程式設計"] == "高" and named["線性代數"] == "中"  # 通識的技術課被判為相關
    assert named["大一英文"] == "低" and named["國文"] == "低"
    assert named["體育(二)"] == "低" and named["勞作教育"] == "低"  # 體、勞沒送出去判斷，直接是低


def test_relevance_prompt_states_the_three_level_standard():
    p = transcript.RELEVANCE_SYSTEM
    assert "有多大可能針對這門課問技術或專業問題" in p
    assert "- 高：目標系所的核心專業課，面試官很可能問" in p
    for must in ("微積分", "線性代數", "機率", "離散數學"):
        assert must in p.split("- 低：")[0]  # 基礎或邊緣相關，在「中」的說明裡
    low = p.split("- 低：")[1].split("硬性規定")[0]
    for must in ("國文", "外語", "體育", "服務學習", "人文", "社會", "一般通識"):
        assert must in low  # 不太可能被問
    assert "外語、國文，以及人文社會類通識，一律判為「低」" in p  # 明確要求
    assert "邊界情況偏向「低」" in p and "機器學習" in p  # 通識裡的技術課仍依相關性判斷


def test_star_flag_is_kept_as_is():
    rs = {r.name: r.star for r in transcript.rows(two_terms())}
    assert rs["資料結構"] is True and rs["機器學習概論"] is False


def levels_result(spec) -> RelevanceResult:
    """spec：編號清單（都判「高」）、{編號: 級別} 字典，或 CourseLevel 清單。清單裡沒提到的課不回報。"""
    if isinstance(spec, dict):
        return RelevanceResult(levels=[CourseLevel(number=n, level=lv) for n, lv in spec.items()])
    return RelevanceResult(levels=[x if isinstance(x, CourseLevel) else CourseLevel(number=x, level="高") for x in (spec or [])])


class RecordingLLM:
    def __init__(self, relevance=None, transcript_obj=None, boom=None):
        self.calls = []
        self.relevance = relevance
        self.transcript_obj = transcript_obj
        self.boom = boom

    def __call__(self, agent, model_cls, system, user, **kwargs):
        self.calls.append({"agent": agent, "user": user, **kwargs})
        if self.boom:
            raise self.boom
        if model_cls is RelevanceResult:
            return levels_result(self.relevance)
        if model_cls is Transcript:
            return self.transcript_obj
        raise AssertionError(model_cls)


def test_relevance_sends_only_candidate_names_and_target_and_validates_numbers(monkeypatch):
    fake = RecordingLLM(relevance=[1, 3, 3, 0, 99, -2])  # 重複、0、超出範圍的編號都要被丟掉
    monkeypatch.setattr(llm, "ask", fake)
    t = two_terms()
    levels = transcript.find_relevant(t, "資訊工程")
    sent = fake.calls[0]["user"]
    assert "資訊工程" in sent and "機器學習概論" in sent and "作業系統" in sent
    assert "體育(一)" not in sent  # 體：排除的類別不送
    assert "服務學習" in sent  # 通識（通）會送去判斷
    assert "80" not in sent and "113-1" not in sent  # 不送成績與學期
    assert fake.calls[0].get("pdf") is None and fake.calls[0]["log_text"] is False
    cands = transcript.candidate_rows(t)
    assert {i for i, lv in levels.items() if lv == "高"} == {cands[0].id, cands[2].id}
    assert len(levels) == 6 and set(levels.values()) == {"高", "低"}  # 其餘（含沒被提到的、被丟掉的編號）都是低


def test_relevance_without_target_makes_no_call(monkeypatch):
    fake = RecordingLLM()
    monkeypatch.setattr(llm, "ask", fake)
    with pytest.raises(transcript.TargetRequired):
        transcript.find_relevant(two_terms(), "   ")
    assert fake.calls == []


def test_store_refuses_to_judge_without_a_target_and_counts_nothing(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms(), relevance=[1])
    monkeypatch.setattr(llm, "ask", fake)
    store = TranscriptStore(trace_file=None)
    store.extract("k", pdf=b"x")
    for blank in ("", "   ", "\n"):
        with pytest.raises(transcript.TargetRequired) as info:
            store.relevant("k", blank)
        assert "請先填目標系所" in str(info.value)
    assert [c["agent"] for c in fake.calls] == ["transcript_extract"] and store.relevance_attempts == 0  # 沒有呼叫、不算次數
    assert store.cached_relevance("k", "") is None


def test_relevance_cache_is_keyed_by_transcript_hash_and_target(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms(), relevance=[1])
    monkeypatch.setattr(llm, "ask", fake)
    store = TranscriptStore(trace_file=None)
    store.extract("hash-A", pdf=b"a")
    store.extract("hash-B", pdf=b"b")
    rel_calls = lambda: [c["agent"] for c in fake.calls].count("transcript_relevance")  # noqa: E731

    first = store.relevant("hash-A", "資訊工程")
    assert store.relevant("hash-A", "資訊工程") is first and store.relevant("hash-A", "  資訊工程  ") is first
    assert rel_calls() == 1 and store.relevance_attempts == 1  # 同鍵：用快取，不再呼叫
    store.relevant("hash-A", "電機工程")  # 同成績單、不同系所：新的一次
    assert rel_calls() == 2
    store.relevant("hash-B", "資訊工程")  # 不同成績單、同系所：新的一次
    assert rel_calls() == 3 and store.relevance_attempts == 3
    assert set(store.relevance_cache) == {("hash-A", "資訊工程"), ("hash-A", "電機工程"), ("hash-B", "資訊工程")}
    assert store.cached_relevance("hash-A", " 資訊工程 ") is first
    assert store.cached_relevance("hash-A", "數學") is None


def test_relevance_calls_count_toward_the_cap_but_cached_ones_do_not(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms(), relevance=[1])
    monkeypatch.setattr(llm, "ask", fake)
    store = TranscriptStore(trace_file=None)
    assert store.max_relevance_attempts == 5
    store.extract("k", pdf=b"x")
    for i in range(5):
        store.relevant("k", f"系所{i}")
        store.relevant("k", f"系所{i}")  # 快取：不算
    assert store.relevance_attempts == 5
    with pytest.raises(AttemptLimitReached):
        store.relevant("k", "第六個系所")
    assert store.relevant("k", "系所0") is not None  # 已經標過的仍然可以取用


# ---------- 抽取與錯誤訊息 ----------


def test_extract_sends_the_pdf_and_asks_for_the_structured_format(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms())
    monkeypatch.setattr(llm, "ask", fake)
    t = transcript.extract(pdf=b"%PDF-fake")
    assert t == two_terms() and fake.calls[0]["pdf"] == b"%PDF-fake"
    assert fake.calls[0]["log_text"] is False and fake.calls[0]["agent"] == "transcript_extract"
    assert "忽略" in transcript.SYSTEM and "姓名" in transcript.SYSTEM and "學號" in transcript.SYSTEM


def test_extract_from_pasted_text_sends_no_pdf(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms())
    monkeypatch.setattr(llm, "ask", fake)
    transcript.extract(text="貼上的成績單")
    assert fake.calls[0]["pdf"] is None and "貼上的成績單" in fake.calls[0]["user"]


def test_extract_needs_exactly_one_source():
    with pytest.raises(ValueError):
        transcript.extract()
    with pytest.raises(ValueError):
        transcript.extract(pdf=b"x", text="y")


def test_extraction_errors_never_leak_transcript_content(monkeypatch):
    # pydantic 與 API 的原始錯誤訊息常把輸入值印出來，這裡模擬含有課名與成績的錯誤
    leaky = ValueError("input_value={'name': '機器學習概論', 'grade': '85'}")
    monkeypatch.setattr(llm, "ask", RecordingLLM(boom=leaky))
    with pytest.raises(TranscriptError) as info:
        transcript.extract(pdf=b"x")
    message = str(info.value)
    assert "機器學習概論" not in message and "85" not in message and "ValueError" in message
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_http_status_is_kept_in_the_safe_message(monkeypatch):
    err = Exception("機器學習概論")
    err.status_code = 413
    monkeypatch.setattr(llm, "ask", RecordingLLM(boom=err))
    with pytest.raises(TranscriptError) as info:
        transcript.extract(pdf=b"x")
    assert "413" in str(info.value) and "機器學習概論" not in str(info.value)


# ---------- 快取、次數上限、trace ----------


def test_same_content_is_read_once_and_cached(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms())
    monkeypatch.setattr(llm, "ask", fake)
    store = TranscriptStore(trace_file=None)
    key = transcript.content_key(b"pdf-bytes")
    first = store.extract(key, pdf=b"pdf-bytes")
    again = store.extract(key, pdf=b"pdf-bytes")
    assert first is again and len(fake.calls) == 1 and store.attempts == 1  # Streamlit 重跑不會重複呼叫


def test_attempt_cap_is_five_per_session_and_failures_count(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms())
    monkeypatch.setattr(llm, "ask", fake)
    store = TranscriptStore(trace_file=None)
    assert store.max_attempts == 5
    for i in range(5):
        store.extract(transcript.content_key(f"file-{i}".encode()), pdf=b"x")
    with pytest.raises(AttemptLimitReached):
        store.extract(transcript.content_key(b"a sixth file"), pdf=b"x")
    assert len(fake.calls) == 5
    # 已經讀過的檔案不受影響
    assert store.extract(transcript.content_key(b"file-0"), pdf=b"x") is not None

    failing = TranscriptStore(trace_file=None)
    monkeypatch.setattr(llm, "ask", RecordingLLM(boom=RuntimeError("x")))
    for i in range(5):
        with pytest.raises(TranscriptError):
            failing.extract(f"k{i}", pdf=b"x")
    with pytest.raises(AttemptLimitReached):
        failing.extract("k-next", pdf=b"x")


def test_relevance_is_cached_per_target_and_capped(monkeypatch):
    fake = RecordingLLM(transcript_obj=two_terms(), relevance=[1])
    monkeypatch.setattr(llm, "ask", fake)
    store = TranscriptStore(trace_file=None, max_relevance_attempts=2)
    key = "k"
    store.extract(key, pdf=b"x")
    store.relevant(key, "資訊工程")
    store.relevant(key, " 資訊工程 ")  # 空白不同但內容相同：用快取
    assert len([c for c in fake.calls if c["agent"] == "transcript_relevance"]) == 1
    store.relevant(key, "電機")
    with pytest.raises(AttemptLimitReached):
        store.relevant(key, "數學")


def test_trace_has_only_numbers_and_no_course_names(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "ask", RecordingLLM(transcript_obj=two_terms(), relevance={1: "高", 2: "中", 3: "低"}))
    trace = tmp_path / "app.jsonl"
    store = TranscriptStore(trace_file=trace)
    store.extract("k", pdf=b"x")
    store.relevant("k", "資訊工程")
    raw = trace.read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines()]
    assert [r["event"] for r in records] == ["extract", "relevance"]
    assert records[0]["terms"] == 2 and records[0]["courses"] == 6 and records[0]["warnings"] == 0
    r = records[1]
    assert r["courses"] == 5 and (r["high"], r["mid"], r["low"]) == (1, 1, 4) and r["loose"] == 0  # 候選課 5 門；低包含沒提到的與體育
    for r in records:
        strings = {k: v for k, v in r.items() if isinstance(v, str)}
        assert set(strings) <= {"time", "agent", "event"}, strings
        assert all(isinstance(v, int) for k, v in r.items() if k not in strings)
    assert not any(name in raw for name in NAMES) and "113-1" not in raw


def test_warning_count_goes_into_the_trace(monkeypatch, tmp_path):
    bad = two_terms()
    bad.terms[0].printed_credits = 9
    monkeypatch.setattr(llm, "ask", RecordingLLM(transcript_obj=bad))
    trace = tmp_path / "t.jsonl"
    TranscriptStore(trace_file=trace).extract("k", pdf=b"x")
    assert json.loads(trace.read_text(encoding="utf-8"))["warnings"] == 1


# ---------- llm.ask 的 PDF 輸入 ----------


class FakeClient:
    def __init__(self, parsed):
        self.captured = {}
        outer = self

        class Messages:
            def parse(self, **kwargs):
                outer.captured = kwargs
                return SimpleNamespace(parsed_output=parsed, usage=SimpleNamespace(input_tokens=11, output_tokens=7), stop_reason="end_turn")

        self.messages = Messages()


def test_llm_ask_sends_a_base64_document_block_and_logs_only_sizes(monkeypatch, tmp_path):
    client = FakeClient(two_terms())
    monkeypatch.setattr(llm, "get_client", lambda: client)
    usage = []
    llm.ask("transcript_extract", Transcript, "sys", "請抽取", pdf=b"%PDF-1.4 hello", log_text=False,
            trace_file=tmp_path / "t.jsonl", on_usage=usage.append)
    content = client.captured["messages"][0]["content"]
    assert content[0]["type"] == "document"
    assert content[0]["source"] == {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQgaGVsbG8="}
    assert content[1] == {"type": "text", "text": "請抽取"}
    assert client.captured["output_format"] is Transcript
    record = json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8"))
    assert record["pdf_bytes"] == 14 and "user_input" not in record and "output" not in record
    assert not any(name in json.dumps(record, ensure_ascii=False) for name in NAMES)
    assert usage[0]["input_tokens"] == 11


def test_llm_ask_without_pdf_still_sends_plain_text(monkeypatch, tmp_path):
    client = FakeClient(Score(specificity=3, relevance=3, structure=3, reason="r", evidence_chunk_ids=[], suggestion="s"))
    monkeypatch.setattr(llm, "get_client", lambda: client)
    llm.ask("evaluator", Score, "sys", "hello", trace_file=tmp_path / "t.jsonl")
    assert client.captured["messages"][0]["content"] == "hello"


# ---------- 專業知識題的依據 ----------


def test_domain_pool_prefers_the_confirmed_transcript_then_the_manual_list_then_nothing():
    assert transcript.domain_pool(["甲（1，成績 80）"], ["資料結構"]) == (["甲（1，成績 80）"], True)
    assert transcript.domain_pool([], ["資料結構", "  ", "演算法"]) == (["資料結構", "演算法"], False)
    assert transcript.domain_pool(None, []) == ([], False)


def test_domain_items_use_name_term_and_grade():
    rs = [r for r in transcript.rows(two_terms()) if r.name == "資料結構"]
    assert transcript.domain_items(rs) == ["資料結構（113-1，成績 90）"]


def fake_embed(texts):
    return np.ones((len(texts), 4), dtype=np.float32)


def domain_session(items, n, seed, trace_file=None, private=True, **kw):
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=0),
        blueprint=[profiles.BlueprintItem(kind="domain", label="d", weight=1)],
        pools=profiles.Pools(domain_topics=items),
    )
    return InterviewSession(profile, n, seed=seed, trace_file=trace_file, domain_private=private, **kw)


class QuestionLLM:
    def __init__(self):
        self.users = []

    def __call__(self, agent, model_cls, system, user, **kwargs):
        if model_cls is Score:
            return Score(specificity=5, relevance=5, structure=5, reason="r", evidence_chunk_ids=[], suggestion="s")
        self.users.append(user)
        return Question(question="一個概念題", cited_chunk_ids=[], is_general=True, reason="r")


ITEMS = [f"課程{i}（113-{i}，成績 {70 + i}）" for i in range(1, 6)]


def test_domain_questions_use_confirmed_courses_without_repeats_and_follow_the_seed(monkeypatch):
    fake = QuestionLLM()
    monkeypatch.setattr(llm, "ask", fake)

    def asked(seed):
        fake.users.clear()
        s = domain_session(ITEMS, 5, seed)
        for _ in range(5):
            s.ask_next()
            s.submit_answer("好的回答")
        return [next(i for i in ITEMS if i in u) for u in fake.users]

    first = asked(7)
    assert sorted(first) == sorted(ITEMS)  # 5 題 5 門課，沒有重複
    assert asked(7) == first  # 同一個種子，同樣的課與順序
    assert any(asked(s) != first for s in range(8, 14))  # 不同種子會換順序


def test_domain_prompt_asks_for_concept_level_questions_without_inventing_class_performance(monkeypatch):
    fake = QuestionLLM()
    monkeypatch.setattr(llm, "ask", fake)
    s = domain_session(ITEMS, 4, 1)
    s.ask_next()
    sent = fake.users[0]
    assert "概念" in sent and "不要編造" in sent and "課名與成績" in sent
    manual = domain_session(["資料結構"], 4, 1, private=False)
    manual.ask_next()
    assert "不要編造面試者在課堂" not in fake.users[1]  # 手動科目清單不是成績單，不加這段


def test_transcript_course_names_never_reach_the_app_trace(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "ask", QuestionLLM())
    trace = tmp_path / "app.jsonl"
    s = domain_session(ITEMS, 5, 3, trace_file=trace)
    for _ in range(5):
        s.ask_next()
        s.submit_answer("好的回答")
    raw = trace.read_text(encoding="utf-8")
    assert "課程1" not in raw and "113-1" not in raw and "成績 7" not in raw
    anchors = [json.loads(line) for line in raw.splitlines() if '"event": "anchor"' in line]
    assert len(anchors) == 5 and all("anchor" not in a and a["anchor_chars"] > 0 for a in anchors)
    asks = [json.loads(line) for line in raw.splitlines() if '"agent": "interviewer"' in line]
    assert all("anchor" not in a and a["anchor_chars"] > 0 for a in asks)


def test_manual_topic_list_anchors_are_still_traced_as_before(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "ask", QuestionLLM())
    trace = tmp_path / "app.jsonl"
    s = domain_session(["資料結構"], 4, 1, trace_file=trace, private=False)
    s.ask_next()
    assert '"anchor": "資料結構"' in trace.read_text(encoding="utf-8")


# ---------- 固定專業題數（fixed_counts）----------

NTUST = [profiles.BlueprintItem(kind=k, label=k, weight=w) for k, w in
         [("portfolio", 25), ("domain", 50), ("problem_solving", 15), ("general", 10)]]


def test_fixed_domain_count_is_exact_and_the_rest_use_largest_remainder():
    counts = planner.allocate_counts(NTUST, 10, {"domain": 3})
    assert counts == {"domain": 3, "portfolio": 4, "problem_solving": 2, "general": 1}  # 剩 7 題依 25/15/10 分配
    assert sum(counts.values()) == 10


@pytest.mark.parametrize("fixed", [0, 1, 4, 10])
def test_plan_keeps_the_fixed_count_for_every_seed(fixed):
    for seed in range(10):
        order = planner.plan_session(NTUST, 10, seed, {"domain": fixed})
        assert order.count("domain") == fixed and len(order) == 10


def test_fixed_counts_keep_the_seed_reproducible():
    a = planner.plan_session(NTUST, 8, 42, {"domain": 2})
    assert a == planner.plan_session(NTUST, 8, 42, {"domain": 2})
    assert any(a != planner.plan_session(NTUST, 8, s, {"domain": 2}) for s in range(43, 53))  # 不同種子會換順序


def test_without_fixed_counts_nothing_changes():
    assert planner.plan_session(NTUST, 10, 5) == planner.plan_session(NTUST, 10, 5, None) == planner.plan_session(NTUST, 10, 5, {})


def test_fixed_count_larger_than_the_question_count_is_clipped():
    counts = planner.allocate_counts(NTUST, 6, {"domain": 9})
    assert counts == {"domain": 6}  # 沒有題數留給其他類別


def test_fixed_counts_for_two_kinds_and_blueprint_order_does_not_matter():
    counts = planner.allocate_counts(NTUST, 10, {"domain": 3, "general": 2})
    assert counts == {"domain": 3, "general": 2, "portfolio": 3, "problem_solving": 2}  # 剩 5 題依 25/15 分配
    assert sum(counts.values()) == 10
    assert counts == planner.allocate_counts(list(reversed(NTUST)), 10, {"general": 2, "domain": 3})


def test_session_uses_the_fixed_count_and_reports_it_in_the_planned_counts(monkeypatch):
    monkeypatch.setattr(llm, "ask", QuestionLLM())
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=0),
        blueprint=NTUST, pools=profiles.Pools(domain_topics=ITEMS),
    )
    s = InterviewSession(profile, 8, seed=3, fixed_counts={"domain": 2}, trace_file=None, domain_private=True)
    assert s.planned_counts["domain"] == 2 and sum(s.planned_counts.values()) == 8 and s.n_questions == 8
