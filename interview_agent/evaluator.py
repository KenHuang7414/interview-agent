"""評分 Agent：依固定標準給分，總分由程式計算。"""
from __future__ import annotations

from . import config, llm
from .models import Question, Score

SYSTEM = (config.PROMPT_DIR / "evaluator.md").read_text(encoding="utf-8")
INPUT_MODES = ("typed", "voice")
BLANK_ANSWERS ={"", "不知道", "不清楚", "不確定", "忘記了", "pass"}


def is_blank_answer(answer: str) -> bool:
    """空白或只回「不知道」的回答不評分，直接由程式判斷，不呼叫模型。"""
    return answer.strip().strip("。.!！ ").lower() in BLANK_ANSWERS


def evaluate(q: Question, answer: str, chunk_by_id: dict, input_mode: str = "typed", **llm_kwargs) -> Score:
    """llm_kwargs 原樣傳給 llm.ask（log_text、trace_file、on_usage、meta）。

    input_mode 是 "typed"（打字）或 "voice"（語音轉文字後經使用者確認），會附在送給模型的資料裡。
    """
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode 只能是 {INPUT_MODES}，但收到 {input_mode!r}")
    context = "\n\n".join(
        f"[{i}] {chunk_by_id[i].text}" for i in q.cited_chunk_ids if i in chunk_by_id
    ) or "（沒有對應的備審資料）"
    user = (
        f"面試問題：{q.question}\n\n"
        f"相關備審資料：\n{context}\n\n"
        f"input_mode：{input_mode}\n\n"
        f"面試者的回答：\n{answer}"
    )
    score = llm.ask("evaluator", Score, SYSTEM, user, **llm_kwargs)
    for name in ("specificity", "relevance", "structure"):
        value = getattr(score, name)
        if not 1 <= value <= 5:
            raise ValueError(f"{name} 應該是 1 到 5，但模型給了 {value}")
    score.evidence_chunk_ids = [i for i in score.evidence_chunk_ids if i in chunk_by_id]
    return score
