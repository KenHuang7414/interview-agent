"""哪些題型這一場出得了：來源欄位沒有資料時，該題型的比重歸零，由其他類型依最大餘數法補上。

純函式，不依賴 Streamlit。
"""
from __future__ import annotations

# 題型 → 「沒資料」時顯示的原因（對應 A1 的欄位）
MISSING_REASONS = {
    "portfolio": "書審資料",
    "research_plan": "研究計畫與讀書計畫",
    "domain": "成績單（也沒有科目清單）",
}


def apply_availability(
    weights: dict[str, int], *, has_portfolio: bool, has_research: bool, has_domain: bool
) -> tuple[dict[str, int], list[str]]:
    """回傳 (調整後的比重, 說明)。只對原本比重大於 0 的題型說明，比重本來就是 0 的不吵人。

    advisor_fit 不在這裡處理：沒填教授文字時維持原本的行為（出題時降級為一般題並提示）。
    """
    available = {"portfolio": has_portfolio, "research_plan": has_research, "domain": has_domain}
    adjusted, notes = dict(weights), []
    for kind, ok in available.items():
        if not ok and adjusted.get(kind, 0) > 0:
            adjusted[kind] = 0
            notes.append(f"未上傳{MISSING_REASONS[kind]}，本場不出此類題")
    return adjusted, notes
