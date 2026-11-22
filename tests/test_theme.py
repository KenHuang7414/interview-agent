"""外觀：色票對比、字級、config.toml 與 theme.py 一致、外觀集中在 theme.py。不啟動瀏覽器，也不呼叫 API。"""
import re
import tomllib
from pathlib import Path

import pytest

from interview_agent import theme

ROOT = Path(__file__).resolve().parent.parent
APP = (ROOT / "app.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("label,fg,bg,need,ratio,ok", theme.check_all())
def test_every_color_pair_meets_its_contrast_requirement(label, fg, bg, need, ratio, ok):
    assert ok, f"{label}：{fg} / {bg} 只有 {ratio:.2f}:1，要求 {need}:1"


def test_requirements_are_wcag_levels():
    needs = {label: need for label, _, _, need in theme.CHECKS}
    assert needs["主要文字 / 米白背景"] == 4.5 and needs["大標題（主色）/ 米白背景"] == 3.0
    assert needs["長條圖：預定色 / 實際色"] == 1.8


def test_contrast_formula_matches_known_values():
    assert theme.contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert theme.contrast_ratio("#777777", "#FFFFFF") == pytest.approx(4.48, abs=0.01)  # WCAG 常見的臨界例子
    assert theme.contrast_ratio("#FAF6EE", "#FAF6EE") == pytest.approx(1.0)


def test_starting_palette_is_kept():
    p = theme.PALETTE
    assert (p["bg"], p["panel"], p["border"], p["text"], p["text2"], p["primary"], p["primary_hover"]) == (
        "#FAF6EE", "#F1E8D8", "#D9CBB3", "#3B2F2A", "#6B5B4E", "#9C5416", "#7F4310")


def test_no_pure_black_no_neon_and_no_pure_white_text_except_on_the_primary_button():
    colors = {v.upper() for v in theme.PALETTE.values()} | {c.upper() for c in theme.CHART_COLORS + list(theme.KIND_COLORS.values())}
    assert "#000000" not in colors
    assert colors.isdisjoint({"#00E5FF", "#FF4FA3", "#FFD166", "#5EF2A6"})  # 舊的螢光色
    text_colors = {theme.PALETTE[k].upper() for k in ("text", "text2", "primary", "success_text", "warning_text", "error_text", "info_text")}
    assert "#FFFFFF" not in text_colors
    assert theme.PALETTE["on_primary"].upper() == "#FFFFFF"  # 只有主色按鈕上的字是白的


def test_font_sizes_and_button_size_follow_the_brief():
    assert theme.FONT_BODY == 18 and theme.FONT_SMALL >= 15
    assert (theme.FONT_H1, theme.FONT_H2, theme.FONT_H3) == (34, 28, 22)
    assert 18 <= theme.FONT_BUTTON <= 20 and 48 <= theme.BUTTON_MIN_HEIGHT <= 52
    assert theme.CONTENT_MAX_WIDTH == 1280 and theme.ANSWER_MAX_WIDTH == 900  # 設定頁／結果頁寬，作答頁窄
    assert len({theme.FONT_H1, theme.FONT_H2, theme.FONT_H3, theme.FONT_BODY}) == 4  # 標題與內文大小都不同
    assert theme.HEADING_WEIGHTS[0] > 400  # 標題比內文粗


def test_only_the_answer_page_gets_the_narrow_width():
    assert theme.width_css("setup") == "" and theme.width_css("result") == ""
    narrow = theme.width_css("interview")
    assert "max-width: 900px" in narrow and "stMainBlockContainer" in narrow and "stBottomBlockContainer" in narrow
    assert "wide" in (ROOT / "app.py").read_text(encoding="utf-8").split("st.set_page_config")[1].split(")")[0]  # layout="wide"


def test_chart_colors_are_two_warm_colors_distinguishable_by_lightness():
    assert theme.contrast_ratio(theme.CHART_PLANNED, theme.CHART_ACTUAL) >= 1.8
    assert theme.luminance(theme.CHART_ACTUAL) > 2 * theme.luminance(theme.CHART_PLANNED)  # 亮度差大，色盲也分得出來


def test_css_is_fully_resolved_and_uses_the_sizes():
    css = theme.CSS
    assert "__" not in css
    for must in ("max-width: 1280px", "font-size: 18px", "font-size: 34px", "font-size: 28px", "font-size: 22px",
                 "min-height: 52px", "font-size: 19px", "opacity: 1 !important", "width: 100%"):
        assert must in css, must
    assert "#00e5ff" not in css.lower() and "gradient" not in css  # 沒有螢光色與漸層


def test_config_toml_matches_theme_py_and_only_uses_options_streamlit_supports():
    text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert text == theme.config_toml(), "請執行 uv run python scripts/check_contrast.py --write-config"
    data = tomllib.loads(text)
    assert data["theme"] == theme.streamlit_theme_options()
    assert data["theme"]["base"] == "light" and data["theme"]["baseFontSize"] == 18
    assert data["client"]["toolbarMode"] == "minimal" and data["browser"]["gatherUsageStats"] is False
    from streamlit import config

    known = set(config._config_options_template)
    missing = [k for k in data["theme"] if f"theme.{k}" not in known]
    assert not missing, f"這個版本的 Streamlit 沒有這些主題選項：{missing}"


def test_appearance_lives_in_theme_py_not_in_app_py():
    assert not re.findall(r"#[0-9A-Fa-f]{6}\b", re.sub(r"theme\.[A-Za-z_]+", "", APP)), "app.py 裡不應該有寫死的色碼"
    assert "<style>" not in APP and "theme.CSS" in APP
    assert 'initial_sidebar_state="collapsed"' in APP  # 側邊欄預設收起


def test_sidebar_is_renamed_but_kept():
    assert "程式決策紀錄" in APP and "活動面板" not in APP.split("def render_activity_panel")[1].split("def render_interview")[0]
