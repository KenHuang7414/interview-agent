"""出題 Agent：根據檢索到的備審資料段落出題，並由程式檢查它引用的段落存不存在。"""
from __future__ import annotations

from . import config, kb, llm, tracing
from .models import Question

SYSTEM = (config.PROMPT_DIR / "interviewer.md").read_text(encoding="utf-8")


def _context(hits) -> str:
    return "\n\n".join(f"[{chunk.id}] {chunk.text}" for chunk, _ in hits)


def check_citations(q: Question, valid_ids: set[str]) -> dict:
    """模型說它引用了哪些段落，不能直接相信。這裡用程式檢查那些 id 是不是真的被檢索到。"""
    invalid = [i for i in q.cited_chunk_ids if i not in valid_ids]
    kept = [i for i in q.cited_chunk_ids if i in valid_ids]
    ok = not invalid and (bool(kept) or q.is_general)
    return {"ok": ok, "invalid_ids": invalid, "kept_ids": kept}


def ask_question(hint: str, chunks, vectors, asked: list[str] | None = None, k: int = 3):
    """回傳 (問題, 引用檢查結果)。引用檢查沒過時，問題會被標成一般題。"""
    hits = kb.search(hint, chunks, vectors, k=k)
    valid_ids = {chunk.id for chunk, _ in hits}
    asked_text = "\n".join(f"- {a}" for a in (asked or [])) or "（還沒有）"
    user = (
        f"備審資料段落（每段開頭中括號裡是段落 id）：\n{_context(hits)}\n\n"
        f"已經問過的問題：\n{asked_text}\n\n"
        f"請出下一題，主題偏向「{hint}」。"
    )
    q = llm.ask(
        "interviewer",
        Question,
        SYSTEM,
        user,
        meta={
            "retrieved": [
                {"id": c.id, "score": round(s, 3), "version": c.version} for c, s in hits
            ]
        },
    )
    check = check_citations(q, valid_ids)
    q.cited_chunk_ids = check["kept_ids"]
    if not q.cited_chunk_ids:
        q.is_general = True
    tracing.log(agent="citation_check", question=q.question, **check)
    return q, check
