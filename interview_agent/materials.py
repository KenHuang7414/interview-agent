"""上傳的備審資料處理：全部只放記憶體，不寫硬碟，也不寫進 data/index。

輸入是 st.file_uploader 給的檔名與 bytes，輸出是和 kb.py 相同格式的 Chunk 與向量。
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import PurePath

import numpy as np

from . import kb
from .kb import Chunk

MAX_CHARS = 500  # 單段超過這個長度就再切
SUPPORTED_SUFFIXES = (".txt", ".md", ".pdf")
PASTED_NAME = "貼上文字.txt"


class MaterialError(ValueError):
    """檔案讀不出內容。訊息可以直接顯示給使用者。"""


class NoTextError(MaterialError):
    """PDF 抽不出任何文字，通常是掃描檔。"""


def extract_text(filename: str, data: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if suffix in (".txt", ".md"):
        for encoding in ("utf-8-sig", "cp950"):  # 繁體中文 Windows 記事本常存成 cp950
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise MaterialError(f"{filename}：無法判斷文字編碼，請另存成 UTF-8 再上傳")
    if suffix == ".pdf":
        return _extract_pdf(filename, data)
    raise MaterialError(f"{filename}：不支援的格式，請上傳 txt、md 或 pdf")


def _extract_pdf(filename: str, data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        # 每頁之間空一行，之後會被當成段落邊界
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:  # pypdf 對壞檔或加密檔會丟各種例外
        raise MaterialError(f"{filename}：PDF 無法讀取（{type(e).__name__}）") from e
    if not text.strip():
        raise NoTextError(
            f"{filename}：這份 PDF 抽不出文字，可能是掃描檔。請把內容貼到「貼上文字」欄位。"
        )
    return text


# ---------- 切段 ----------


def _split_long(body: str, max_chars: int) -> list[str]:
    """把過長的內容切成 max_chars 以內：先依空行，再依句號，最後硬切。"""
    if len(body) <= max_chars:
        return [body]
    pieces: list[str] = []
    buf = ""

    def push(part: str) -> None:
        nonlocal buf
        if buf and len(buf) + len(part) + 1 > max_chars:
            pieces.append(buf)
            buf = ""
        buf = f"{buf}\n{part}" if buf else part

    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            push(para)
            continue
        for sentence in re.findall(r"[^。！？!?；;\n]+[。！？!?；;\n]?", para):
            sentence = sentence.strip()
            while len(sentence) > max_chars:  # 一句就超過上限，只好硬切
                push(sentence[:max_chars])
                sentence = sentence[max_chars:]
            if sentence:
                push(sentence)
    if buf:
        pieces.append(buf)
    return pieces


def split_text(text: str, source: str, version: str = "", stem: str | None = None,
               max_chars: int = MAX_CHARS) -> list[Chunk]:
    """有「## 」標題就依標題切，否則依空行切；單段太長再切。每段記錄 id、來源檔名、標題。"""
    stem = stem or PurePath(source).stem
    sections: list[tuple[str, str]] = []  # (標題, 內容)

    if re.search(r"^## ", text, flags=re.MULTILINE):
        title, buf = None, []

        def flush() -> None:
            body = "\n".join(buf).strip()
            if body:
                sections.append((title or "開頭", body))

        for line in text.splitlines():
            if line.startswith("## "):
                flush()
                title, buf = line[3:].strip(), []
            elif line.startswith("# ") and title is None:
                continue  # 檔案最上面的一級標題只是文件名稱，不是內容
            else:
                buf.append(line)
        flush()
    else:
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if para:
                first_line = para.splitlines()[0].strip()
                sections.append((first_line[:15] + ("…" if len(first_line) > 15 else ""), para))

    chunks: list[Chunk] = []
    for title, body in sections:
        pieces = _split_long(body, max_chars)
        for n, piece in enumerate(pieces, start=1):
            piece_title = title if len(pieces) == 1 else f"{title}（{n}/{len(pieces)}）"
            chunks.append(
                Chunk(f"{stem}#{len(chunks)}", source, piece_title, f"{piece_title}\n{piece}", version)
            )
    return chunks


@dataclass
class MaterialSet:
    chunks: list[Chunk] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # 讀不出來的檔案與原因
    scanned_pdfs: list[str] = field(default_factory=list)  # 需要改用貼上文字的 PDF


def build_chunks(files: list[tuple[str, bytes]], pasted_text: str = "") -> MaterialSet:
    """files 是 [(檔名, bytes)]。單一檔案失敗不影響其他檔案。"""
    result = MaterialSet()
    used_stems: set[str] = set()

    def add(name: str, text: str, data: bytes, stem: str | None = None) -> None:
        stem = stem or PurePath(name).stem
        # 段落 id 要讓模型能原樣抄寫：中文或特殊字元的檔名，模型常會只抄一部分，所以改用 ASCII 前綴
        if not re.fullmatch(r"[A-Za-z0-9_-]+", stem):
            stem = f"file{len(used_stems) + 1}"
        unique, n = stem, 2
        while unique in used_stems:  # 不同檔案同名時，段落 id 不能撞
            unique, n = f"{stem}~{n}", n + 1
        used_stems.add(unique)
        version = hashlib.sha256(data).hexdigest()[:8]
        result.chunks.extend(split_text(text, name, version, stem=unique))

    for name, data in files:
        try:
            add(name, extract_text(name, data), data)
        except NoTextError as e:
            result.errors.append(str(e))
            result.scanned_pdfs.append(name)
        except MaterialError as e:
            result.errors.append(str(e))
    if pasted_text.strip():
        add(PASTED_NAME, pasted_text, pasted_text.encode("utf-8"), stem="pasted")
    return result


def embed_chunks(chunks: list[Chunk], embed_fn=None) -> np.ndarray:
    """只在記憶體裡算向量，不像 kb.build_index 會寫 data/index 快取。"""
    if not chunks:
        return np.zeros((0, 0), dtype=np.float32)
    embed_fn = embed_fn or kb.embed
    return embed_fn([c.text for c in chunks])


# ---------- 欄位式上傳：每個欄位各自切段、各自檢索 ----------

FIELD_PORTFOLIO = "portfolio"  # 書審資料（其他有利審查資料）
FIELD_RESEARCH = "research"  # 研究計畫
FIELD_STUDY = "study"  # 讀書計畫
FIELD_TRANSCRIPT = "transcript"  # 成績單：不切段、不檢索，由 transcript.py 抽取成課程表
FIELD_LABELS = {
    FIELD_PORTFOLIO: "書審資料",
    FIELD_RESEARCH: "研究計畫",
    FIELD_STUDY: "讀書計畫",
    FIELD_TRANSCRIPT: "成績單",
}
# 段落 id 的 ASCII 前綴。完整的 id 是「欄位碼 + 檔案序號 # 段落序號」，例如 pf1#0、rp2#3；
# 貼上的文字用 p 當檔案序號，例如 pfp#0。同樣的輸入一定得到同樣的 id。
FIELD_ID_PREFIX = {FIELD_PORTFOLIO: "pf", FIELD_RESEARCH: "rp", FIELD_STUDY: "sp"}
# 題型只能從它對應欄位的段落檢索
KIND_FIELDS = {
    "portfolio": (FIELD_PORTFOLIO,),
    "research_plan": (FIELD_RESEARCH, FIELD_STUDY),
}

MIN_PARA_CHARS = 150  # 段落短於這個長度就和相鄰段落合併（暫定值）
MAX_PARA_CHARS = 600  # 段落長於這個長度就切開（暫定值）

_SENTENCE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;\n]?")


def extract_pdf_pages(filename: str, data: bytes, label: str = "貼上文字") -> list[str]:
    """每頁一個字串（沒有文字的頁是空字串）。全部都抽不出文字時丟 NoTextError。"""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception as e:  # pypdf 對壞檔或加密檔會丟各種例外
        raise MaterialError(f"{filename}：PDF 無法讀取（{type(e).__name__}）") from e
    if not any(p.strip() for p in pages):
        raise NoTextError(
            f"{filename}：這份 PDF 抽不出文字，可能是掃描檔。請把內容貼到「{label}」的貼上文字欄位。"
        )
    return pages


def _cut(text: str, max_chars: int) -> list[str]:
    """把一段切成每塊不超過 max_chars：先依換行累積，單行太長再依句號切，最後才硬切。"""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    buf = ""

    def push(part: str) -> None:
        nonlocal buf
        if buf and len(buf) + 1 + len(part) > max_chars:
            pieces.append(buf)
            buf = ""
        buf = f"{buf}\n{part}" if buf else part

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            push(line)
            continue
        for sentence in _SENTENCE.findall(line):
            s = sentence.strip()
            while len(s) > max_chars:  # 一句就超過上限，只好硬切
                push(s[:max_chars])
                s = s[max_chars:]
            if s:
                push(s)
    if buf:
        pieces.append(buf)
    return pieces


def _merge_short(units: list[str], min_chars: int, max_chars: int) -> list[str]:
    """過短的單位和相鄰的合併，合併後不超過 max_chars；合不進去的短單位就保持原樣。"""
    merged: list[str] = []
    cur = ""
    for u in units:
        if not cur:
            cur = u
        elif len(cur) < min_chars and len(cur) + 1 + len(u) <= max_chars:
            cur = f"{cur}\n{u}"
        else:
            merged.append(cur)
            cur = u
    if cur:
        merged.append(cur)
    if len(merged) >= 2 and len(merged[-1]) < min_chars and len(merged[-2]) + 1 + len(merged[-1]) <= max_chars:
        merged[-2:] = [f"{merged[-2]}\n{merged[-1]}"]
    return merged


def split_paragraphs(
    pages: list[tuple[int | None, str]],
    *,
    source: str,
    id_prefix: str,
    version: str,
    origin: str,
    min_chars: int = MIN_PARA_CHARS,
    max_chars: int = MAX_PARA_CHARS,
) -> list[Chunk]:
    """沒有 markdown 標題的文字（PDF、貼上的純文字）依「空行、換行」切段。

    pages 是 [(頁碼或 None, 該頁文字)]。先依空行分成段落，過長的依換行與句號再切，
    過短的在同一頁內合併；段落不會跨頁，所以每段都有確定的頁碼。
    """
    chunks: list[Chunk] = []
    for page_no, text in pages:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
        units = [piece for b in blocks for piece in _cut(b, max_chars)]
        for body in _merge_short(units, min_chars, max_chars):
            n = len(chunks)
            title = f"{origin} 第{page_no}頁" if page_no else f"{origin} 第{n + 1}段"
            chunks.append(Chunk(f"{id_prefix}#{n}", source, title, f"{title}\n{body}", version, page_no, origin))
    return chunks


def _split_free_text(text: str, *, source: str, id_prefix: str, version: str, origin: str) -> list[Chunk]:
    """txt、md 與貼上的文字：有「## 」標題就依標題切，沒有就依空行與換行切。"""
    if re.search(r"^## ", text, flags=re.MULTILINE):
        chunks = split_text(text, source, version, stem=id_prefix)
        for c in chunks:
            c.origin = origin
        return chunks
    return split_paragraphs([(None, text)], source=source, id_prefix=id_prefix, version=version, origin=origin)


def build_field_chunks(field_key: str, files: list[tuple[str, bytes]], pasted_text: str = "") -> MaterialSet:
    """把一個上傳欄位的檔案與貼上文字切成段落。單一檔案失敗不影響其他檔案。"""
    label, prefix = FIELD_LABELS[field_key], FIELD_ID_PREFIX[field_key]
    result = MaterialSet()
    for n, (name, data) in enumerate(files, start=1):
        id_prefix, version = f"{prefix}{n}", hashlib.sha256(data).hexdigest()[:8]
        try:
            if PurePath(name).suffix.lower() == ".pdf":
                pages = extract_pdf_pages(name, data, label)
                chunks = split_paragraphs(
                    list(enumerate(pages, start=1)), source=name, id_prefix=id_prefix, version=version, origin=label
                )
            else:
                text = extract_text(name, data)  # txt、md；不支援的格式會丟 MaterialError
                chunks = _split_free_text(text, source=name, id_prefix=id_prefix, version=version, origin=label)
        except NoTextError as e:
            result.errors.append(str(e))
            result.scanned_pdfs.append(name)
            continue
        except MaterialError as e:
            result.errors.append(str(e))
            continue
        result.chunks.extend(chunks)
    if pasted_text.strip():
        version = hashlib.sha256(pasted_text.encode("utf-8")).hexdigest()[:8]
        result.chunks.extend(
            _split_free_text(pasted_text, source=f"{label}（貼上文字）", id_prefix=f"{prefix}p", version=version, origin=label)
        )
    return result
