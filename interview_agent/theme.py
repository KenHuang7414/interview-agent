"""外觀只放在這裡：色票、字級、CSS，以及 .streamlit/config.toml 的主題選項。

- 色票與字級是常數；改外觀只改這個檔案，再執行 `uv run python scripts/check_contrast.py --write-config`
  重新產生 config.toml（測試會檢查 config.toml 與這裡一致）。
- 對比用 WCAG 2.x 的相對亮度公式計算。CHECKS 列出每一組「文字/背景」的最低要求，測試會逐組檢查。
- 不依賴 Streamlit，所以測試可以直接 import。

Streamlit 1.67 能用 config.toml 主題設定的：底色、主色、文字色、邊框色、基準字級、標題字級與字重、圓角、
狀態色（綠、橙、紅、黃、藍）、圖表分類色、dataframe 的框線與表頭色。主題設定做不到的，才用下面的自訂 CSS：
內容寬度、按鈕最小高度與字級、輸入框與標籤字級、自訂 HTML 元件（題目對話框、評分卡、標籤、欄位標題）。
"""
from __future__ import annotations

import re

# ---------- 色票（淺色、暖色系；沒有純黑、純白、螢光色）----------
PALETTE = {
    "bg": "#FAF6EE",  # 背景米白
    "panel": "#F1E8D8",  # 區塊底色奶茶色
    "surface": "#FFFDF8",  # 卡片、對話框、按鈕的底（比背景再亮一點，但不是純白）
    "border": "#D9CBB3",  # 細分隔線、卡片邊框（裝飾用）
    "border_strong": "#A68F6B",  # 輸入框、表格的邊框（需要看得出來的元件邊界）
    "text": "#3B2F2A",  # 主要文字深褐
    "text2": "#6B5B4E",  # 次要文字
    "primary": "#9C5416",  # 主色焦糖褐
    "primary_hover": "#7F4310",  # 按下或懸停
    "on_primary": "#FFFFFF",  # 主色上的字
    "success_text": "#34503A", "success_bg": "#E3EAD9", "success": "#4F6F52",  # 灰綠
    "warning_text": "#5E4A10", "warning_bg": "#F3E8C6", "warning": "#8A6D1E",  # 灰黃
    "error_text": "#7E2A1F", "error_bg": "#F3DAD2", "error": "#A63D2F",  # 磚紅
    "info_text": "#4A3D33", "info_bg": "#E9E2D3", "info": "#8A6B4A",  # 提示（暖灰）
    "track": "#E4D6BD",  # 進度條、分數條的底
}

# 長條圖：預定 / 實際。深焦糖與琥珀：亮度差大，色盲也分得出來；長條另外加深色外框與數字標籤。
CHART_PLANNED = "#8C4A12"
CHART_ACTUAL = "#D9A14A"
CHART_COLORS = [CHART_PLANNED, CHART_ACTUAL, "#556B2F", "#55607A", "#7A4A6B", "#2F6B6B"]

# 題型標籤的文字與邊框色（放在奶茶色底上）
KIND_COLORS = {
    "portfolio": "#8C4A12",
    "research_plan": "#55607A",
    "advisor_fit": "#7A4A6B",
    "domain": "#556B2F",
    "problem_solving": "#2F6B6B",
    "general": "#6B4F2F",
    "intro": "#A63D2F",
}

# ---------- 字級（px）----------
FONT_BODY = 18
FONT_SMALL = 15.5  # 說明與小字不小於 15
FONT_H1 = 34  # 頁面大標題
FONT_H2 = 28  # 區塊標題
FONT_H3 = 22  # 小標
FONT_BUTTON = 19
BUTTON_MIN_HEIGHT = 52
CONTENT_MAX_WIDTH = 1280  # 設定頁與結果頁：兩欄並排需要寬度；寬螢幕仍置中，不拉滿
ANSWER_MAX_WIDTH = 900  # 作答頁（題目與輸入框）：維持窄寬度，閱讀與輸入比較舒服
FONT_STACK = '"Noto Sans TC", "Microsoft JhengHei", "PingFang TC", "Heiti TC", "Segoe UI", system-ui, sans-serif'
HEADING_SIZES = [f"{FONT_H1}px", f"{FONT_H2}px", f"{FONT_H3}px", "20px", "19px", "18px"]
HEADING_WEIGHTS = [700, 700, 600, 600, 600, 600]

# ---------- 對比 ----------


def _lin(c: float) -> float:
    c /= 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _p(name: str) -> str:
    return PALETTE[name]


# (說明, 前景, 背景, 最低對比)。一般文字 4.5；大標題 3；兩色圖形 1.8。
CHECKS: list[tuple[str, str, str, float]] = [
    ("主要文字 / 米白背景", _p("text"), _p("bg"), 4.5),
    ("主要文字 / 奶茶色區塊", _p("text"), _p("panel"), 4.5),
    ("主要文字 / 卡片底", _p("text"), _p("surface"), 4.5),
    ("次要文字 / 卡片底", _p("text2"), _p("surface"), 4.5),
    ("次要文字 / 米白背景", _p("text2"), _p("bg"), 4.5),
    ("次要文字 / 奶茶色區塊", _p("text2"), _p("panel"), 4.5),
    ("白字 / 主色按鈕", _p("on_primary"), _p("primary"), 4.5),
    ("白字 / 懸停按鈕", _p("on_primary"), _p("primary_hover"), 4.5),
    ("主色文字 / 米白背景", _p("primary"), _p("bg"), 4.5),
    ("主色文字 / 奶茶色區塊", _p("primary"), _p("panel"), 4.5),
    ("大標題（主色）/ 米白背景", _p("primary"), _p("bg"), 3.0),
    ("大標題（主要文字）/ 米白背景", _p("text"), _p("bg"), 3.0),
    ("輸入框邊框 / 米白背景", _p("border_strong"), _p("bg"), 2.0),
    ("成功文字 / 成功底色", _p("success_text"), _p("success_bg"), 4.5),
    ("成功文字 / 米白背景", _p("success_text"), _p("bg"), 4.5),
    ("警告文字 / 警告底色", _p("warning_text"), _p("warning_bg"), 4.5),
    ("警告文字 / 米白背景", _p("warning_text"), _p("bg"), 4.5),
    ("錯誤文字 / 錯誤底色", _p("error_text"), _p("error_bg"), 4.5),
    ("錯誤文字 / 米白背景", _p("error_text"), _p("bg"), 4.5),
    ("提示文字 / 提示底色", _p("info_text"), _p("info_bg"), 4.5),
    ("圖例與座標軸文字 / 米白背景", _p("text"), _p("bg"), 4.5),
    ("長條圖：預定色 / 實際色", CHART_PLANNED, CHART_ACTUAL, 1.8),
    ("長條圖：預定色 / 米白背景", CHART_PLANNED, _p("bg"), 3.0),
    ("分數條填色 / 分數條底", _p("primary"), _p("track"), 3.0),
]
CHECKS += [(f"題型標籤「{kind}」/ 奶茶色底", color, _p("panel"), 4.5) for kind, color in KIND_COLORS.items()]


def check_all() -> list[tuple[str, str, str, float, float, bool]]:
    """回傳 [(說明, 前景, 背景, 最低要求, 實際對比, 是否達標)]。"""
    return [(label, fg, bg, need, (r := contrast_ratio(fg, bg)), r >= need) for label, fg, bg, need in CHECKS]


# ---------- config.toml 的主題選項 ----------


def streamlit_theme_options() -> dict:
    """要寫進 .streamlit/config.toml [theme] 的選項。Streamlit 1.67 支援這些鍵（已用 config 模組核對）。"""
    return {
        "base": "light",
        "primaryColor": _p("primary"),
        "backgroundColor": _p("bg"),
        "secondaryBackgroundColor": _p("panel"),
        "textColor": _p("text"),
        "borderColor": _p("border_strong"),
        "showWidgetBorder": True,
        "baseFontSize": FONT_BODY,
        "baseRadius": "0.6rem",
        "buttonRadius": "0.6rem",
        "linkColor": _p("primary"),
        "headingFontSizes": HEADING_SIZES,
        "headingFontWeights": HEADING_WEIGHTS,
        "greenColor": _p("success"), "greenTextColor": _p("success_text"), "greenBackgroundColor": _p("success_bg"),
        "yellowColor": _p("warning"), "yellowTextColor": _p("warning_text"), "yellowBackgroundColor": _p("warning_bg"),
        "orangeColor": _p("warning"), "orangeTextColor": _p("warning_text"), "orangeBackgroundColor": _p("warning_bg"),
        "redColor": _p("error"), "redTextColor": _p("error_text"), "redBackgroundColor": _p("error_bg"),
        "blueColor": _p("info"), "blueTextColor": _p("info_text"), "blueBackgroundColor": _p("info_bg"),
        "chartCategoricalColors": CHART_COLORS,
        "dataframeBorderColor": _p("border_strong"),
        "dataframeHeaderBackgroundColor": _p("panel"),
        "dataframeHeaderTextColor": _p("text"),
        "showSidebarBorder": True,
    }


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return f'"{v}"'


TABLE_ROW_HEIGHT = 46  # 成績單科目表格的列高（px）；表格文字大小跟著主題的 baseFontSize 走


def config_toml() -> str:
    lines = ["# 由 interview_agent/theme.py 產生：要改外觀請改 theme.py，再執行", "# uv run python scripts/check_contrast.py --write-config", "[theme]"]
    lines += [f"{k} = {_toml_value(v)}" for k, v in streamlit_theme_options().items()]
    # toolbarMode = minimal：收掉右上角的 Deploy 按鈕，它會蓋到內容
    lines += ["", "[client]", 'toolbarMode = "minimal"', "", "[browser]", "gatherUsageStats = false", ""]
    return "\n".join(lines)


# ---------- 自訂 CSS（主題設定做不到的部分）----------
_CSS = """
<style>
:root { --bg: __bg__; --panel: __panel__; --border: __border__; --border-strong: __border_strong__; --text: __text__;
  --text2: __text2__; --primary: __primary__; --primary-hover: __primary_hover__; --track: __track__; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp [data-testid="stMarkdownContainer"] {
  font-family: __font__;
}
/* 圖示是用字型畫的，不能被上面的中文字型蓋掉，否則會變成 arrow_right、upload 這種文字 */
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
  font-family: "Material Symbols Rounded", "Material Icons" !important;
}
/* ===== 頁面外框：所有外層容器都和頁面同色，沒有邊框、陰影與裝飾線；瀏覽器的捲軸與表單元件也固定用淺色 ===== */
:root { color-scheme: light; }
html, body, .stApp, [data-testid="stApp"], [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {
  background: var(--bg); border: 0; box-shadow: none; outline: 0; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stHeader"]::before, [data-testid="stHeader"]::after, [data-testid="stApp"]::before, [data-testid="stApp"]::after { content: none; }
.stApp { color: var(--text); font-size: __body__px; line-height: 1.75; }
/* 內容寬度：設定頁與結果頁 __width__px 置中，不要整頁拉很寬；作答頁另有較窄的覆蓋（見 width_css） */
.block-container, [data-testid="stMainBlockContainer"] { max-width: __width__px; margin: 0 auto; padding: 2.5rem 1.5rem 5rem; }
[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--border); }
[data-testid="stSidebar"][aria-expanded="false"] { border: 0; box-shadow: none; }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { max-width: none; }

/* ===== 標題層級：頁面大標題 34 / 區塊標題 28 / 小標 22，大小與字重都不同 ===== */
.hero-title { font-size: __h1__px; font-weight: 800; line-height: 1.35; margin: 0 0 .3rem 0; color: var(--text); text-align: center; }
.hero-sub { font-size: __body__px; color: var(--text2); text-align: center; margin-bottom: 1.2rem; }
.section-title { font-size: __h2__px; font-weight: 700; line-height: 1.4; text-align: center; color: var(--text);
  margin: 2.6rem 0 .4rem 0; padding-bottom: .55rem; border-bottom: 1px solid var(--border-strong); }
.section-hint { font-size: __small__px; color: var(--text2); text-align: center; margin-bottom: 1rem; }
.sub-title { font-size: __h3__px; font-weight: 600; line-height: 1.45; margin: 1.6rem 0 .5rem 0; color: var(--text); }
.stApp h1 { font-size: __h1__px; font-weight: 700; } .stApp h2 { font-size: __h2__px; font-weight: 700; }
.stApp h3 { font-size: __h3__px; font-weight: 600; }

/* ===== 說明、標籤、輸入框、訊息 ===== */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stApp small {
  font-size: __small__px !important; color: var(--text2) !important; opacity: 1 !important; line-height: 1.65; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { font-size: 17px; font-weight: 600; color: var(--text); }
[data-testid="stTooltipIcon"] svg { width: 20px; height: 20px; }
[data-testid="stWidgetLabel"] p, .stApp label p, .stApp label { font-size: __body__px; font-weight: 600; color: var(--text); }
.stApp input, .stApp textarea, [data-baseweb="select"] > div { font-size: __body__px; color: var(--text); }
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div { min-height: 48px; border-color: var(--border-strong); background: __surface__; }
.stApp textarea { line-height: 1.7; }
[data-testid="stAlert"] { font-size: 17px; padding: .85rem 1.1rem; border-radius: .6rem; }
[data-testid="stAlert"] p { font-size: 17px; line-height: 1.7; }
[data-testid="stExpander"] { border: 1px solid var(--border-strong); border-radius: .6rem; background: transparent; }
[data-testid="stExpander"] summary { font-size: 20px; font-weight: 600; padding: .7rem 1rem; }
[data-testid="stExpander"] summary p { font-size: 20px; font-weight: 600; }
[data-testid="stChatInput"] textarea { font-size: __body__px; line-height: 1.6; color: var(--text); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--text2); opacity: 1; }
[data-testid="stBottomBlockContainer"] { max-width: __width__px; margin: 0 auto; padding-left: 1.5rem; padding-right: 1.5rem; }
[data-testid="stMetricValue"] { font-size: 28px; } [data-testid="stMetricLabel"] p { font-size: __small__px; }
hr { border-color: var(--border); }

/* ===== 按鈕：字 19px、高 52px、內距足夠；主要按鈕滿版 ===== */
.stButton > button, .stDownloadButton > button, [data-testid^="stBaseButton"] {
  font-size: __button__px; font-weight: 600; min-height: __btn_h__px; padding: .6rem 1.4rem; border-radius: .6rem; line-height: 1.4;
  border: 1.5px solid var(--border-strong); color: var(--text); background: __surface__;
}
.stButton > button p, .stDownloadButton > button p, [data-testid^="stBaseButton"] p { font-size: __button__px; font-weight: 600; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--primary); color: var(--primary-hover); background: var(--panel); }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: var(--primary); color: __on_primary__; border: 1.5px solid var(--primary); width: 100%; min-height: 56px; font-size: 20px;
}
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { color: __on_primary__; font-size: 20px; }
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { background: var(--primary-hover); border-color: var(--primary-hover); color: __on_primary__; }
.stButton > button:disabled, [data-testid^="stBaseButton"]:disabled { opacity: .55; }
.stButton > button:focus-visible, [data-testid^="stBaseButton"]:focus-visible { outline: 3px solid var(--primary); outline-offset: 2px; }

/* ===== 設定頁：欄位標題與必要／可選標示 ===== */
.field-head { display: flex; align-items: center; gap: .7rem; margin: 1.6rem 0 .2rem 0; }
.field-name { font-size: __h3__px; font-weight: 600; color: var(--text); }
.badge { display: inline-block; padding: .1rem .7rem; border-radius: 999px; font-size: __small__px; font-weight: 700; border: 1.5px solid; }
.badge-required { color: __error_text__; border-color: __error__; background: __error_bg__; }
.badge-optional { color: var(--text2); border-color: var(--border-strong); background: var(--panel); }
.field-purpose { font-size: __small__px; color: var(--text2); margin-bottom: .6rem; line-height: 1.65; min-height: 3.3em; }  /* 預留兩行，2×2 的格子才對得齊 */

/* ===== 面試畫面 ===== */
.avatar-wrap { text-align: center; padding-top: .5rem; }
.avatar-emoji { font-size: 7rem; line-height: 1.1; }
.avatar-img { width: 100%; max-width: 240px; border-radius: 18px; border: 1px solid var(--border-strong); box-shadow: 0 2px 8px rgba(59, 47, 42, .15); }
.avatar-name { margin-top: .4rem; color: var(--text2); font-weight: 600; font-size: __body__px; }
.meta-row { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; margin-bottom: .6rem; }
.pill { display: inline-block; padding: .2rem .9rem; border-radius: 999px; font-size: 16px; font-weight: 600;
  border: 1.5px solid var(--border-strong); background: var(--panel); color: var(--text); }
.pill-progress { border-color: var(--primary); color: var(--primary-hover); background: __surface__; }
.progress-track { height: 8px; border-radius: 8px; background: var(--track); margin-bottom: 1rem; }
.progress-fill { height: 100%; border-radius: 8px; background: var(--primary); }
.dialog { position: relative; padding: 1.6rem 1.7rem 1.4rem; margin-top: 1.1rem; border-radius: 16px; background: __surface__;
  border: 1.5px solid var(--border-strong); box-shadow: 0 2px 8px rgba(59, 47, 42, .10);
  animation-duration: .5s; animation-timing-function: ease-out; animation-fill-mode: both; }
.dialog.fade0 { animation-name: fadeUp0; } .dialog.fade1 { animation-name: fadeUp1; }
.nametag { position: absolute; top: -16px; left: 22px; padding: .22rem 1.1rem; border-radius: 999px; font-weight: 700; font-size: 17px;
  color: __on_primary__; background: var(--primary); }
.q-text { font-size: 23px; line-height: 1.85; color: var(--text); font-weight: 500; }
.q-reason { margin-top: .8rem; font-size: __small__px; color: var(--text2); line-height: 1.65; }
.answer-box { margin-top: .9rem; padding: .9rem 1.1rem; border-radius: 12px; background: var(--panel); border: 1px solid var(--border-strong); font-size: 17px; line-height: 1.75; }
.answer-label { font-size: __small__px; color: var(--primary-hover); font-weight: 700; margin-bottom: .2rem; }
@keyframes fadeUp0 { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fadeUp1 { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }

/* ===== 評分卡 ===== */
.scorecard { margin-top: 1.2rem; padding: 1.3rem 1.5rem; border-radius: 16px; background: __surface__; border: 1.5px solid var(--border-strong);
  box-shadow: 0 2px 8px rgba(59, 47, 42, .10); font-size: 17px; animation: fadeUp0 .4s ease-out both; }
.score-row { display: flex; align-items: center; gap: .9rem; margin: .55rem 0; }
.score-label { width: 6rem; font-weight: 600; font-size: 17px; }
.score-track { flex: 1; height: 16px; border-radius: 10px; background: var(--track); overflow: hidden; }
.score-fill { height: 100%; border-radius: 10px; }
.lv-high, .lv-mid, .lv-low { background: var(--primary); }
.score-num { width: 2.6rem; text-align: right; font-weight: 800; font-size: 19px; }
.avg-big { font-size: 2.2rem; font-weight: 800; color: var(--primary); }
.score-text { margin-top: .7rem; line-height: 1.8; font-size: 17px; }
.score-text b { color: var(--primary-hover); }

/* ===== 結果頁：統計卡片橫向排列 ===== */
.stat-card { padding: 1.1rem 1.3rem; border-radius: 14px; background: __surface__; border: 1.5px solid var(--border-strong); height: 100%; }
.stat-label { font-size: __small__px; color: var(--text2); font-weight: 600; margin-bottom: .35rem; line-height: 1.5; }
.stat-value { font-size: 26px; font-weight: 700; color: var(--text); line-height: 1.35; }

/* ===== 活動面板（程式決策紀錄）與結果 ===== */
.event { font-size: __small__px; line-height: 1.6; padding: .35rem 0; border-bottom: 1px dashed var(--border-strong); color: var(--text); }
.event-time { color: var(--text2); margin-right: .4rem; }
.result-card { margin: .5rem 0; padding: .9rem 1.1rem; border-radius: 14px; background: var(--panel); border: 1px solid var(--border); }
@media (prefers-reduced-motion: reduce) { .dialog, .scorecard { animation: none !important; } }
@media (max-width: 700px) { .hero-title { font-size: 28px; } .section-title { font-size: 24px; } .q-text { font-size: 20px; } }
</style>
"""


def build_css() -> str:
    values = {**PALETTE, "font": FONT_STACK, "body": FONT_BODY, "small": FONT_SMALL, "h1": FONT_H1, "h2": FONT_H2, "h3": FONT_H3,
              "button": FONT_BUTTON, "btn_h": BUTTON_MIN_HEIGHT, "width": CONTENT_MAX_WIDTH}
    css = _CSS
    for key, value in values.items():
        css = css.replace(f"__{key}__", str(value))
    leftover = re.findall(r"__[a-z0-9_]+__", css)
    if leftover:
        raise ValueError(f"CSS 裡還有沒替換掉的變數：{sorted(set(leftover))}")
    return css


CSS = build_css()


def width_css(stage: str) -> str:
    """依畫面決定內容最大寬度：作答頁較窄（含底部輸入框），設定頁與結果頁沿用 CSS 裡的寬度。"""
    if stage != "interview":
        return ""
    return (f'<style>.block-container, [data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] '
            f"{{ max-width: {ANSWER_MAX_WIDTH}px; }}</style>")
