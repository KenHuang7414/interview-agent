"""放進 HTML 或 JavaScript 之前的跳脫工具。獨立成模組，是為了讓測試可以不啟動 Streamlit 就能 import。"""
from __future__ import annotations

import json


def js_string(text: str) -> str:
    """轉成安全的 JavaScript 字串字面值（含前後的雙引號）。

    題目是 LLM 的輸出，不能讓它跳出字串或結束 <script>。
    json.dumps 預設 ensure_ascii=True：引號、反斜線、換行與所有非 ASCII 字元（含 U+2028／2029）都會跳脫；
    再把 < > & 也換成 \\uXXXX，這樣輸出裡不會出現 "</script>"、"<!--" 之類的字串。
    """
    out = json.dumps(text)
    return out.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
