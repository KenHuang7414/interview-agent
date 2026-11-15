"""上傳資料處理測試：全部在記憶體裡完成，不呼叫 API，也不寫硬碟。"""
import builtins
import hashlib
import io
import os
from pathlib import Path

import numpy as np

from interview_agent import kb, materials
from interview_agent.materials import MAX_CHARS


def fake_embed(texts):
    """測試用的替身向量：依字元雜湊，不需要下載模型。"""
    vecs = np.zeros((len(texts), 32), dtype=np.float32)
    for row, text in enumerate(texts):
        for ch in text:
            vecs[row, ord(ch) % 32] += 1
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def make_text_pdf(text: str) -> bytes:
    """手工組一個只有一行英文字的最小 PDF。"""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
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


def make_blank_pdf() -> bytes:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_text_with_headings_is_split_by_heading():
    text = "# 文件名稱\n\n## 自傳\n我喜歡寫程式。\n\n## 專題\n負責後端。\n第二行。\n"
    chunks = materials.split_text(text, "我的資料.md", "abc")
    assert [c.title for c in chunks] == ["自傳", "專題"]
    assert [c.id for c in chunks] == ["我的資料#0", "我的資料#1"]
    assert all(c.source == "我的資料.md" and c.version == "abc" for c in chunks)
    assert chunks[1].text == "專題\n負責後端。\n第二行。"


def test_text_without_headings_is_split_by_blank_lines():
    text = "第一段的內容。\n\n第二段的內容。\n還有一行。\n\n\n第三段的內容。"
    chunks = materials.split_text(text, "a.txt")
    assert len(chunks) == 3
    assert "還有一行" in chunks[1].text
    assert chunks[0].title.startswith("第一段")


def test_long_paragraph_is_split_again():
    sentence = "這是一個用來測試切段的句子，長度大約是二十多個字。"
    text = sentence * 60  # 一整段、沒有空行，遠超過上限
    chunks = materials.split_text(text, "long.txt")
    assert len(chunks) > 1
    for c in chunks:
        body = c.text.split("\n", 1)[1]
        assert len(body) <= MAX_CHARS
    joined = "".join(c.text.split("\n", 1)[1].replace("\n", "") for c in chunks)
    assert joined == text  # 沒有掉字


def test_long_section_under_heading_is_split_and_titled():
    para = "這是第一個測試句子。" * 30
    text = f"## 專題\n{para}\n\n{para}\n\n{para}\n"
    chunks = materials.split_text(text, "p.md")
    assert len(chunks) >= 2
    assert chunks[0].title.startswith("專題（1/")
    assert all(len(c.text.split("\n", 1)[1]) <= MAX_CHARS for c in chunks)


def test_sample_portfolio_splits_like_kb():
    path = Path("data/sample/portfolio.md")
    mine = materials.split_text(path.read_text(encoding="utf-8"), path.name, stem=path.stem)
    theirs = kb.split_markdown(path)
    assert [(c.id, c.title, c.text) for c in mine] == [(c.id, c.title, c.text) for c in theirs]


def test_text_pdf_is_extracted():
    result = materials.build_chunks([("resume.pdf", make_text_pdf("Hello interview agent"))])
    assert not result.errors
    assert "Hello interview agent" in result.chunks[0].text
    assert result.chunks[0].source == "resume.pdf"


def test_scanned_pdf_gives_clear_error():
    result = materials.build_chunks([("scan.pdf", make_blank_pdf())])
    assert result.chunks == []
    assert result.scanned_pdfs == ["scan.pdf"]
    assert "貼上文字" in result.errors[0]


def test_broken_file_does_not_stop_other_files():
    files = [("bad.pdf", b"not a pdf"), ("ok.txt", "一段文字".encode("utf-8"))]
    result = materials.build_chunks(files)
    assert len(result.chunks) == 1 and len(result.errors) == 1


def test_unsupported_format_and_cp950_text():
    assert "不支援" in materials.build_chunks([("a.docx", b"x")]).errors[0]
    result = materials.build_chunks([("big5.txt", "繁體中文的內容".encode("cp950"))])
    assert "繁體中文的內容" in result.chunks[0].text


def test_same_filename_and_pasted_text_get_unique_ids():
    result = materials.build_chunks(
        [("a.txt", "甲".encode()), ("a.txt", "乙".encode())], pasted_text="丙"
    )
    ids = [c.id for c in result.chunks]
    assert len(ids) == len(set(ids)) == 3


def test_chunk_ids_are_ascii_so_the_model_can_copy_them():
    result = materials.build_chunks(
        [("我的備審資料.md", "## 標題\n內容".encode()), ("cv-2024.txt", "乙".encode())], pasted_text="丙"
    )
    assert [c.id for c in result.chunks] == ["file1#0", "cv-2024#0", "pasted#0"]
    assert result.chunks[0].source == "我的備審資料.md"  # 檔名還是記在 source


def test_version_is_content_hash():
    data = "內容".encode("utf-8")
    chunk = materials.build_chunks([("a.txt", data)]).chunks[0]
    assert chunk.version == hashlib.sha256(data).hexdigest()[:8]


def test_processing_writes_nothing_to_disk(tmp_path, monkeypatch):
    """處理與向量化的過程不可以寫任何檔案，更不可以動 data/index。"""
    monkeypatch.chdir(tmp_path)
    index_dir = Path(__file__).resolve().parent.parent / "data" / "index"
    before = {p.name: p.stat().st_mtime_ns for p in index_dir.glob("*")} if index_dir.exists() else {}

    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            raise AssertionError(f"不應該寫檔：{file}")
        return real_open(file, mode, *args, **kwargs)

    def no_write(*args, **kwargs):
        raise AssertionError("不應該寫檔")

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "write_text", no_write)
    monkeypatch.setattr(Path, "write_bytes", no_write)
    monkeypatch.setattr(Path, "mkdir", no_write)
    monkeypatch.setattr(os, "makedirs", no_write)

    files = [
        ("a.md", "## 標題\n內容".encode("utf-8")),
        ("b.pdf", make_text_pdf("Hello")),
        ("c.pdf", make_blank_pdf()),
    ]
    result = materials.build_chunks(files, pasted_text="貼上的內容")
    vectors = materials.embed_chunks(result.chunks, fake_embed)
    assert vectors.shape[0] == len(result.chunks) == 3

    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == []
    after = {p.name: p.stat().st_mtime_ns for p in index_dir.glob("*")} if index_dir.exists() else {}
    assert before == after


def test_empty_input_gives_no_vectors():
    assert materials.embed_chunks([], fake_embed).shape[0] == 0
