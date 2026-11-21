"""知識庫：把備審資料切段、轉成向量，並檢索最相關的段落。

用法（在專案根目錄）：
    uv run python -m interview_agent.kb "你為什麼想讀研究所"
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path("data/sample")  # 真實資料請放 data/private，並確認已加進 .gitignore
INDEX_DIR = Path("data/index")  # 向量快取，也要加進 .gitignore
# 先執行 list_models.py 看要選擇哪一種模型
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"


@dataclass
class Chunk:
    id: str
    source: str
    title: str
    text: str
    version: str  # 來源檔案內容的 hash 前 8 碼，檔案一改版本就變
    page: int | None = None  # PDF 的頁碼（1 起算）；沒有頁碼概念的來源是 None
    origin: str = ""  # 來自哪個上傳欄位（例如「書審資料」「讀書計畫」），沒有欄位概念時是空字串


def file_version(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def split_markdown(path: Path) -> list[Chunk]:
    """依「## 」標題切段，每個標題底下的內容是一段。"""
    version = file_version(path)
    text = path.read_text(encoding="utf-8")
    chunks: list[Chunk] = []
    title: str | None = None
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if title and body:
            chunks.append(
                Chunk(f"{path.stem}#{len(chunks)}", path.name, title, f"{title}\n{body}", version)
            )

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            title, buf = line[3:].strip(), []
        else:
            buf.append(line)
    flush()
    return chunks


def load_chunks(data_dir: Path = DATA_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(data_dir.glob("*.md")):
        chunks.extend(split_markdown(path))
    return chunks


_model = None


def embed(texts: list[str]) -> np.ndarray:
    """用 fastembed 在本機算向量，回傳已正規化的矩陣（每列一段）。"""
    global _model
    if _model is None:
        from fastembed import TextEmbedding  # 第一次執行會下載模型

        _model = TextEmbedding(model_name=EMBED_MODEL)
    vecs = np.array(list(_model.embed(texts)), dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def build_index(chunks: list[Chunk], embed_fn=None) -> np.ndarray:
    """有快取就直接讀，檔案改版或換模型就重新計算。"""
    embed_fn = embed_fn or embed
    meta_path, vec_path = INDEX_DIR / "meta.json", INDEX_DIR / "vectors.npy"
    meta = {
        "model": EMBED_MODEL,
        "versions": sorted({c.version for c in chunks}),
        "ids": [c.id for c in chunks],
    }
    if meta_path.exists() and vec_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) == meta:
            print("[索引] 內容沒有變，使用快取")
            return np.load(vec_path)
    print("[索引] 內容或模型有變，重新計算向量")
    vectors = embed_fn([c.text for c in chunks])
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vectors)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return vectors


def search(query: str, chunks: list[Chunk], vectors: np.ndarray, k: int = 3, embed_fn=None):
    """回傳相似度最高的 k 段，格式是 (段落, 分數)。向量已正規化，內積就是餘弦相似度。"""
    embed_fn = embed_fn or embed
    q = embed_fn([query])[0]
    scores = vectors @ q
    top = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in top]


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "你為什麼想讀研究所"
    chunks = load_chunks()
    vectors = build_index(chunks)
    print(f"共 {len(chunks)} 段，模型 {EMBED_MODEL}")
    print(f"問題：{query}\n")
    for chunk, score in search(query, chunks, vectors):
        print(f"{score:.3f}  [{chunk.id}] {chunk.title}（版本 {chunk.version}）")
        print("      " + chunk.text.replace("\n", " ")[:50] + "...")
