"""A1：欄位式上傳的測試。段落切分、id 規則、欄位與題型的對應、欄位為空時的配額。不呼叫 API。"""
import re

import numpy as np
import pytest

from interview_agent import availability, llm, materials, planner, profiles
from interview_agent.kb import Chunk
from interview_agent.materials import (
    FIELD_PORTFOLIO,
    FIELD_RESEARCH,
    FIELD_STUDY,
    KIND_FIELDS,
    MAX_PARA_CHARS,
    MIN_PARA_CHARS,
    build_field_chunks,
    split_paragraphs,
)
from interview_agent.models import Question, Score
from interview_agent.session import InterviewSession

SENT = "這是一個用來測試的句子。"  # 12 字


def para(n_chars: int) -> str:
    return (SENT * (n_chars // len(SENT) + 1))[:n_chars]


def split(pages, **kw):
    return split_paragraphs(pages, source="a.pdf", id_prefix="pf1", version="v", origin="書審資料", **kw)


def text_pdf(pages: list[list[str]]) -> bytes:
    """手工組多頁、每頁數行英文字的 PDF。每行的 y 座標不同，pypdf 會用換行分開。"""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font_no = 3 + 2 * len(pages)
    for i, lines in enumerate(pages):
        page_no, content_no = 3 + 2 * i, 4 + 2 * i
        ops = "".join(f"BT /F1 12 Tf 20 {180 - 14 * j} Td ({line}) Tj ET\n" for j, line in enumerate(lines))
        stream = ops.encode()
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {content_no} 0 R"
            f" /Resources << /Font << /F1 {font_no} 0 R >> >> >>".encode()
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return out


# ---------- 段落切分 ----------


def test_length_limits_are_constants():
    assert (MIN_PARA_CHARS, MAX_PARA_CHARS) == (150, 600)


def test_blank_lines_split_paragraphs_and_each_keeps_its_page():
    p1 = para(200)
    p2 = para(300)
    chunks = split([(1, f"{p1}\n\n{p2}"), (2, para(250))])
    assert [(c.page) for c in chunks] == [1, 1, 2]
    assert [c.id for c in chunks] == ["pf1#0", "pf1#1", "pf1#2"]
    assert all(c.origin == "書審資料" and c.source == "a.pdf" for c in chunks)
    assert chunks[0].title == "書審資料 第1頁" and chunks[0].text.startswith("書審資料 第1頁\n")


def test_short_paragraphs_are_merged_within_a_page():
    chunks = split([(1, f"{para(40)}\n\n{para(50)}\n\n{para(60)}\n\n{para(400)}")])
    bodies = [c.text.split("\n", 1)[1] for c in chunks]
    assert len(chunks) == 2  # 三個短段合成一段，400 字那段獨立
    assert all(len(b) <= MAX_PARA_CHARS for b in bodies)
    assert len(bodies[0]) >= MIN_PARA_CHARS  # 合併後達到下限
    assert len(bodies[0].replace("\n", "")) == 150  # 沒有掉字


def test_paragraphs_never_cross_pages():
    chunks = split([(1, para(40)), (2, para(40))])
    assert [c.page for c in chunks] == [1, 2]  # 兩個短段在不同頁，不合併


def test_long_paragraph_is_cut_to_at_most_max_chars_without_losing_text():
    long_text = para(2000)
    chunks = split([(3, long_text)])
    bodies = [c.text.split("\n", 1)[1] for c in chunks]
    assert len(chunks) >= 4
    assert all(len(b) <= MAX_PARA_CHARS for b in bodies)
    assert "".join(b.replace("\n", "") for b in bodies) == long_text
    assert {c.page for c in chunks} == {3}


def test_lines_without_blank_lines_are_grouped_by_newline_up_to_the_limits():
    lines = "\n".join(para(40) for _ in range(30))  # 沒有空行的 PDF 文字：1200 字、30 行
    bodies = [c.text.split("\n", 1)[1] for c in split([(1, lines)])]
    assert len(bodies) >= 2 and all(MIN_PARA_CHARS <= len(b) <= MAX_PARA_CHARS for b in bodies[:-1])


def test_a_lone_short_page_stays_as_its_own_chunk():
    chunks = split([(1, para(30))])
    assert len(chunks) == 1 and chunks[0].page == 1


def test_free_text_without_page_numbers_titles_by_order():
    chunks = split([(None, f"{para(200)}\n\n{para(200)}")])
    assert [c.title for c in chunks] == ["書審資料 第1段", "書審資料 第2段"] and all(c.page is None for c in chunks)


# ---------- id 規則 ----------


def test_ids_are_ascii_stable_and_unique_across_fields():
    files = [("成績與作品.md", ("## 標題\n" + para(200)).encode()), ("b.txt", para(300).encode())]
    first = build_field_chunks(FIELD_PORTFOLIO, files, pasted_text=para(100))
    again = build_field_chunks(FIELD_PORTFOLIO, files, pasted_text=para(100))
    assert [c.id for c in first.chunks] == [c.id for c in again.chunks]  # 同樣輸入、同樣 id
    assert [c.id for c in first.chunks] == ["pf1#0", "pf2#0", "pfp#0"]
    assert all(re.fullmatch(r"[a-z0-9]+#\d+", c.id) for c in first.chunks)
    ids = [c.id for field in (FIELD_PORTFOLIO, FIELD_RESEARCH, FIELD_STUDY)
           for c in build_field_chunks(field, files, para(100)).chunks]
    assert len(ids) == len(set(ids))  # 三個欄位的 id 不會撞


def test_pdf_pages_become_chunks_with_page_numbers():
    pdf = text_pdf([["Page one first line", "Page one second line"], ["Page two line"]])
    result = build_field_chunks(FIELD_RESEARCH, [("plan.pdf", pdf)])
    assert not result.errors
    assert [c.page for c in result.chunks] == [1, 2]
    assert result.chunks[0].id == "rp1#0" and "Page one first line" in result.chunks[0].text
    assert result.chunks[0].origin == "研究計畫"


def test_scanned_pdf_error_points_to_the_paste_box_of_that_field():
    from pypdf import PdfWriter
    import io

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    result = build_field_chunks(FIELD_STUDY, [("scan.pdf", buf.getvalue())])
    assert result.chunks == [] and result.scanned_pdfs == ["scan.pdf"]
    assert "讀書計畫" in result.errors[0] and "貼上文字" in result.errors[0]


def test_txt_with_markdown_headings_still_splits_by_heading_and_gets_the_origin():
    result = build_field_chunks(FIELD_PORTFOLIO, [("a.md", "## 自傳\n我喜歡寫程式。\n\n## 專題\n負責後端。".encode())])
    assert [c.title for c in result.chunks] == ["自傳", "專題"] and {c.origin for c in result.chunks} == {"書審資料"}


# ---------- 欄位對應與檢索範圍 ----------


def test_kind_to_field_mapping():
    assert KIND_FIELDS == {"portfolio": ("portfolio",), "research_plan": ("research", "study")}


def fake_embed(texts):
    vecs = np.zeros((len(texts), 16), dtype=np.float32)
    for row, text in enumerate(texts):
        for ch in text:
            vecs[row, ord(ch) % 16] += 1
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class IdsLLM:
    """記錄每次出題時送給模型的段落 id，並照第一個 id 引用。"""

    def __init__(self):
        self.seen: list[list[str]] = []

    def __call__(self, agent, model_cls, system, user, **kwargs):
        if model_cls is Score:
            return Score(specificity=5, relevance=5, structure=5, reason="r", evidence_chunk_ids=[], suggestion="s")
        ids = re.findall(r"^\[([^\]]+)\] ", user, flags=re.MULTILINE)
        self.seen.append(ids)
        return Question(question="題", cited_chunk_ids=ids[:1], is_general=False, reason="r")


def make_field(field, prefix_text, n=3):
    chunks = build_field_chunks(field, [], "\n\n".join(f"{prefix_text}{i}：" + para(160) for i in range(n))).chunks
    return chunks, fake_embed([c.text for c in chunks])


def test_each_kind_retrieves_only_from_its_own_fields(monkeypatch):
    fake = IdsLLM()
    monkeypatch.setattr(llm, "ask", fake)
    pf, pf_v = make_field(FIELD_PORTFOLIO, "專題")
    rp, rp_v = make_field(FIELD_RESEARCH, "研究")
    sp, sp_v = make_field(FIELD_STUDY, "讀書")
    research = (rp + sp, np.vstack([rp_v, sp_v]))
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=0),
        blueprint=[
            profiles.BlueprintItem(kind="portfolio", label="p", weight=1, hint="專題"),
            profiles.BlueprintItem(kind="research_plan", label="r", weight=1, hint="研究"),
        ],
    )
    s = InterviewSession(
        profile, 6, seed=0, materials={"portfolio": (pf, pf_v), "research_plan": research},
        embed_fn=fake_embed, trace_file=None,
    )
    for _ in range(6):
        s.ask_next()
        s.submit_answer("好的回答")
    by_kind = list(zip(s.plan, fake.seen))
    assert {"portfolio", "research_plan"} == set(s.plan)
    for kind, ids in by_kind:
        assert ids, kind
        prefixes = {i.split("#")[0] for i in ids}
        if kind == "portfolio":
            assert prefixes <= {"pf1", "pfp"}, ids  # 只有書審資料欄位的段落
        else:
            assert prefixes <= {"rp1", "rpp", "sp1", "spp"}, ids  # 只有研究計畫與讀書計畫的段落


def test_research_plan_can_use_either_of_its_two_fields():
    rp, _ = make_field(FIELD_RESEARCH, "研究")
    sp, _ = make_field(FIELD_STUDY, "讀書")
    assert {c.origin for c in rp + sp} == {"研究計畫", "讀書計畫"}  # 段落有標來源


def test_a_kind_without_material_has_no_search_function():
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=0),
        blueprint=[profiles.BlueprintItem(kind="general", label="g", weight=1)],
    )
    pf, pf_v = make_field(FIELD_PORTFOLIO, "專題")
    s = InterviewSession(profile, 4, seed=0, materials={"portfolio": (pf, pf_v)}, embed_fn=fake_embed, trace_file=None)
    assert s.search_fn("portfolio") is not None and s.search_fn("research_plan") is None


def test_old_chunks_and_vectors_arguments_still_feed_both_retrieval_kinds():
    chunks = [Chunk(f"doc#{i}", "d", f"t{i}", f"t{i}\n內容", "v") for i in range(2)]
    profile = profiles.Profile(
        id="t", name="測試", disclaimer="x",
        persona=profiles.Persona(name="教授", tone="自然", followup_depth=0),
        blueprint=[profiles.BlueprintItem(kind="general", label="g", weight=1)],
    )
    s = InterviewSession(profile, 4, seed=0, chunks=chunks, vectors=fake_embed([c.text for c in chunks]), trace_file=None)
    assert s.search_fn("portfolio") is not None and s.search_fn("research_plan") is not None


# ---------- 欄位為空時的配額 ----------

NCU = {"portfolio": 40, "research_plan": 30, "advisor_fit": 20, "domain": 0, "problem_solving": 0, "general": 10}


def counts_for(weights, n=6, **availability_kw):
    adjusted, notes = availability.apply_availability(weights, **availability_kw)
    blueprint = [profiles.BlueprintItem(kind=k, label=k, weight=w) for k, w in adjusted.items() if w > 0]
    return planner.allocate_counts(blueprint, n), notes


def test_all_fields_present_changes_nothing():
    counts, notes = counts_for(NCU, has_portfolio=True, has_research=True, has_domain=True)
    assert counts == {"portfolio": 2, "research_plan": 2, "advisor_fit": 1, "general": 1} and notes == []


def test_empty_portfolio_field_zeroes_that_kind_and_the_rest_fill_in_by_largest_remainder():
    counts, notes = counts_for(NCU, has_portfolio=False, has_research=True, has_domain=True)
    # 剩下 30/20/10 共 6 題 → 3/2/1
    assert counts == {"research_plan": 3, "advisor_fit": 2, "general": 1}
    assert notes == ["未上傳書審資料，本場不出此類題"]
    assert sum(counts.values()) == 6


def test_research_plan_needs_either_research_or_study_material():
    counts, notes = counts_for(NCU, has_portfolio=True, has_research=False, has_domain=True)
    assert "research_plan" not in counts and notes == ["未上傳研究計畫與讀書計畫，本場不出此類題"]
    assert sum(counts.values()) == 6


def test_domain_without_transcript_or_topic_list_is_zeroed():
    weights = {**NCU, "domain": 30}
    counts, notes = counts_for(weights, has_portfolio=True, has_research=True, has_domain=False)
    assert "domain" not in counts and notes == ["未上傳成績單（也沒有科目清單），本場不出此類題"]


def test_no_note_when_the_weight_was_already_zero():
    counts, notes = counts_for(NCU, has_portfolio=True, has_research=True, has_domain=False)  # domain 本來就是 0
    assert notes == []


def test_everything_missing_leaves_only_kinds_that_need_no_upload():
    counts, notes = counts_for(NCU, has_portfolio=False, has_research=False, has_domain=False)
    assert counts == {"advisor_fit": 4, "general": 2}  # 20:10 → 4:2；advisor_fit 沒填文字時出題時才降級
    assert len(notes) == 2
