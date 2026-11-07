"""邊界測試表的第一列：回答很長但沒有內容，分數不能比短而具體的回答高。

這個測試會真的呼叫 API，而且模型的結果會有一點浮動，所以預設不執行。
PowerShell 執行方式：
    $env:RUN_LLM_TESTS="1"; uv run python -m pytest tests/test_matrix.py -s
"""
import os

import pytest

from interview_agent import evaluator, kb
from interview_agent.models import Question

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LLM_TESTS") != "1", reason="會呼叫 API，需要 RUN_LLM_TESTS=1 才執行"
)

LONG_EMPTY = (
    "我覺得這個專題讓我學到非常多，整個過程我都非常努力。"
    "我也很重視團隊合作，和組員之間的溝通一直都很順暢。"
    "過程中遇到不少困難，但是我都有想辦法克服，也從中得到很大的成長。"
    "我認為這次經驗對我未來的學習和工作都很有幫助，讓我更了解自己的優點和不足。"
    "最後我們也順利完成了作品，我覺得非常有成就感，也很感謝老師和同學的幫助。"
) * 4

SHORT_SPECIFIC = (
    "我負責後端的資料庫設計和 API。最困難的是課程資料來源不一致，"
    "我花了兩週寫程式整理資料，並加入檢查機制，避免重複和錯誤的課程代碼。"
)


def _score(answer: str):
    chunks = kb.load_chunks()
    by_id = {c.id: c for c in chunks}
    project = next(c for c in chunks if "專題" in c.title)
    q = Question(
        question="你在大三下的專題裡負責什麼？遇到最困難的是什麼？",
        cited_chunk_ids=[project.id],
        is_general=False,
        reason="測試用",
    )
    return evaluator.evaluate(q, answer, by_id)


def test_long_empty_answer_scores_lower_than_short_specific_one():
    long_empty = _score(LONG_EMPTY)
    short = _score(SHORT_SPECIFIC)
    print(f"\n很長但空洞：{long_empty.average()}　{long_empty.reason}")
    print(f"短但具體：{short.average()}　{short.reason}")
    assert short.average() > long_empty.average()
