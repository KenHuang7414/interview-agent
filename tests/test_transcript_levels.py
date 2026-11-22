"""成績單的三級相關度：解析、預設勾選、排序穩定、勾選覆寫、過鬆警告。全部是純函式，不呼叫 API。"""
import pytest

from interview_agent import transcript
from interview_agent.transcript import CourseLevel, RelevanceResult, Term, Transcript
from test_transcript import course, term


def sample():
    """6 門課：必修×2、通識技術課、通識人文、體育、勞作；成績有數字、P、空白。"""
    return Transcript(terms=[
        term("A", [course("資料結構", 3, "85", "必"), course("機器學習", 3, "60", "通"), course("哲學概論", 2, "90", "通")]),
        term("B", [course("體育(三)", 1, "70", "體"), course("勞作教育", 0, "P", "勞"), course("演算法", 3, "", "必")]),
    ])


def named(t, levels):
    by_id = {r.id: r.name for r in transcript.rows(t)}
    return {by_id[i]: lv for i, lv in levels.items()}


def result(*pairs):
    return RelevanceResult(levels=[CourseLevel(number=n, level=lv) for n, lv in pairs])


# ---------- 三級解析 ----------


def test_three_levels_are_parsed_and_excluded_categories_are_low_without_judgement():
    t = sample()
    cands = transcript.candidate_rows(t)  # 資料結構、機器學習、哲學概論、演算法（體、勞不在裡面）
    assert [r.name for r in cands] == ["資料結構", "機器學習", "哲學概論", "演算法"]
    parsed = transcript.parse_levels(result((1, "高"), (2, "中"), (3, "低"), (4, "高")), 4)
    assert parsed == {1: "高", 2: "中", 3: "低", 4: "高"}


def test_parse_drops_bad_numbers_and_keeps_the_first_of_duplicates():
    parsed = transcript.parse_levels(result((0, "高"), (5, "高"), (-1, "中"), (2, "中"), (2, "高"), (1, "低")), 4)
    assert parsed == {2: "中", 1: "低"}


def test_the_schema_only_accepts_the_three_levels():
    with pytest.raises(ValueError):
        CourseLevel(number=1, level="很高")
    assert transcript.LEVELS == ("高", "中", "低")


def test_courses_the_model_did_not_mention_default_to_low(monkeypatch):
    from interview_agent import llm
    from test_transcript import RecordingLLM

    monkeypatch.setattr(llm, "ask", RecordingLLM(relevance={1: "高"}))  # 只回了第 1 門
    t = sample()
    levels = transcript.find_relevant(t, "資訊工程")
    assert named(t, levels) == {"資料結構": "高", "機器學習": "低", "哲學概論": "低", "體育(三)": "低", "勞作教育": "低", "演算法": "低"}


def test_ti_and_lao_are_low_even_before_any_judgement():
    t = sample()
    rs = {r.name: r for r in transcript.rows(t)}
    assert transcript.row_level(rs["體育(三)"], None) == "低" and transcript.row_level(rs["勞作教育"], None) == "低"
    assert transcript.row_level(rs["資料結構"], None) is None  # 其他課還沒判斷


# ---------- 預設勾選 ----------


def test_default_include_rule_high_and_mid_yes_low_no_ti_lao_never():
    t = sample()
    rs = {r.name: r for r in transcript.rows(t)}
    levels = {rs["資料結構"].id: "高", rs["機器學習"].id: "中", rs["哲學概論"].id: "低",
              rs["演算法"].id: "高", rs["體育(三)"].id: "低", rs["勞作教育"].id: "低"}
    d = {n: transcript.default_include(r, levels) for n, r in rs.items()}
    assert d == {"資料結構": True, "機器學習": True, "哲學概論": False, "演算法": True, "體育(三)": False, "勞作教育": False}


def test_even_a_judged_high_ti_course_is_not_checked_by_default():
    t = sample()
    r = next(r for r in transcript.rows(t) if r.name == "體育(三)")
    assert transcript.default_include(r, {r.id: "高"}) is False  # 體、勞不用判斷，也不預設勾


def test_before_judgement_everything_except_ti_and_lao_is_checked():
    t = sample()
    d = {r.name: transcript.default_include(r, None) for r in transcript.rows(t)}
    assert d == {"資料結構": True, "機器學習": True, "哲學概論": True, "演算法": True, "體育(三)": False, "勞作教育": False}


def test_missing_level_for_a_judged_transcript_counts_as_low():
    t = sample()
    r = next(r for r in transcript.rows(t) if r.name == "資料結構")
    assert transcript.row_level(r, {}) == "低" and transcript.default_include(r, {}) is False


# ---------- 排序穩定 ----------


def test_order_is_grade_ascending_with_p_and_missing_last_and_ties_by_term():
    t = sample()
    order = [r.name for r in transcript.sort_rows(transcript.rows(t))]
    assert order == ["機器學習", "體育(三)", "資料結構", "哲學概論", "勞作教育", "演算法"]  # 60、70、85、90、P、空白


def test_order_does_not_depend_on_levels_selection_or_edits():
    t = sample()
    baseline = [r.id for r in transcript.sort_rows(transcript.rows(t))]
    # 排序只看抽取出來的成績；改勾選、改相關度都不影響，重複排序結果完全一樣
    for _ in range(3):
        assert [r.id for r in transcript.sort_rows(transcript.rows(t))] == baseline


# ---------- 勾選覆寫（使用者手動勾選）----------


def test_selection_uses_manual_overrides_and_defaults_for_the_rest():
    t = sample()
    rows_ = transcript.rows(t)
    rs = {r.name: r for r in rows_}
    levels = {rs["資料結構"].id: "高", rs["機器學習"].id: "低", rs["哲學概論"].id: "低", rs["演算法"].id: "中"}
    over = {rs["哲學概論"].id: True, rs["資料結構"].id: False}  # 手動：加回低的、取消高的
    sel = transcript.selection(rows_, levels, over)
    assert {n: sel[r.id] for n, r in rs.items()} == {
        "資料結構": False, "機器學習": False, "哲學概論": True, "演算法": True, "體育(三)": False, "勞作教育": False}


def test_overrides_keep_only_what_differs_from_the_defaults_and_follow_new_defaults_later():
    t = sample()
    rows_ = transcript.rows(t)
    rs = {r.name: r for r in rows_}
    includes = {r.id: transcript.default_include(r, None) for r in rows_}
    includes[rs["哲學概論"].id] = False  # 使用者取消了一門
    includes[rs["體育(三)"].id] = True  # 並加進體育
    over = transcript.overrides_from(rows_, None, includes)
    assert over == {rs["哲學概論"].id: False, rs["體育(三)"].id: True}
    # 之後判斷出相關度，預設改變：沒手動改過的課跟著新預設，手動改過的保留
    levels = {rs["資料結構"].id: "低", rs["機器學習"].id: "高", rs["哲學概論"].id: "高", rs["演算法"].id: "高"}
    sel = transcript.selection(rows_, levels, over)
    assert sel[rs["資料結構"].id] is False and sel[rs["機器學習"].id] is True  # 跟著新預設
    assert sel[rs["哲學概論"].id] is False and sel[rs["體育(三)"].id] is True  # 手動的保留


# ---------- 過鬆警告 ----------


def test_more_than_eighty_percent_high_or_mid_is_loose():
    assert transcript.loose_judgement({str(i): "高" if i < 9 else "低" for i in range(10)}, 10) == (9, True)  # 90%
    assert transcript.loose_judgement({str(i): "中" if i < 5 else "低" for i in range(5)}, 5) == (5, True)
    assert transcript.loose_judgement({str(i): "高" if i < 8 else "低" for i in range(10)}, 10) == (8, False)  # 剛好八成不算「超過」
    assert transcript.loose_judgement({str(i): "高" if i < 3 else "低" for i in range(10)}, 10) == (3, False)
    assert transcript.loose_judgement({}, 0) == (0, False)


def test_count_levels():
    assert transcript.count_levels({"a": "高", "b": "中", "c": "中", "d": "低"}) == {"高": 1, "中": 2, "低": 1}
    assert transcript.LOOSE_SHARE == 0.8
