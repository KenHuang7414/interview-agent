"""版面並排、結果頁統計卡片、頁面外框 CSS、側邊欄預設收合、評分 prompt 的兩句補充。全部不呼叫 API。"""
import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from interview_agent import config, llm, theme
from interview_agent.models import Question, Score

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")


def widget_labels(block) -> list[str]:
    out = []
    for child in block.children.values():
        if hasattr(child, "children"):
            out += widget_labels(child)
        elif getattr(child, "label", None):
            out.append(str(child.label))
    return out


def column_rows(at):
    """頁面頂層每一排並排的欄：[[第 1 欄的元件標籤…], [第 2 欄的元件標籤…]]。"""
    rows = []
    for block in at.main.children.values():
        kids = list(getattr(block, "children", {}).values())
        if kids and all(type(k).__name__ == "Column" for k in kids):
            rows.append([widget_labels(k) for k in kids])
    return rows


def has(prefix, labels):
    return any(label.startswith(prefix) for label in labels)


@pytest.fixture
def fake_llm(monkeypatch):
    def fake_ask(agent, model_cls, system, user, **kwargs):
        if model_cls is Question:
            return Question(question="替身題目", cited_chunk_ids=[], is_general=True, reason="r")
        return Score(specificity=4, relevance=4, structure=4, reason="r", evidence_chunk_ids=[], suggestion="s")

    monkeypatch.setattr(llm, "ask", fake_ask)
    monkeypatch.setattr(config, "APP_TRACE_FILE", None)


# ---------- 設定頁左右並排 ----------


def test_interviewer_settings_are_side_by_side():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    rows = column_rows(at)
    assert any(len(r) == 2 and has("面試風格設定檔", r[0]) and has("目標系所", r[1]) for r in rows)  # 風格 | 目標系所
    assert any(len(r) == 2 and r[0] == ["題數"] and has("模擬模式", r[1]) and has("固定自我介紹", r[1]) for r in rows)  # 題數 | 兩個開關


def test_uploads_are_a_two_by_two_grid():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    uploads = [r for r in column_rows(at) if any(has("上傳", col) for col in r)]
    assert len(uploads) == 2
    first, second = uploads
    assert has("上傳 PDF", first[0]) and has("上傳檔案", first[1])  # 成績單 | 書審資料
    assert has("上傳檔案", second[0]) and has("上傳檔案", second[1])  # 研究計畫 | 讀書計畫
    for row in uploads:  # 兩欄各有「或貼上文字」的貼上框
        assert all(any(lbl.startswith("貼上") for lbl in col) for col in row)


def test_every_widget_key_is_unchanged():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    keys = {w.key for group in (at.toggle, at.slider, at.selectbox, at.text_input, at.text_area, at.number_input, at.checkbox)
            for w in group}
    for expected in ("n_g0", "simulation_g0", "intro_g0", "profile_id_g0", "target_dept_g0", "fixed_g0", "seed_g0", "rate_g0",
                     "limit_g0", "domain_fixed_g0", "advisor_g0", "pasted_transcript_g0", "pasted_portfolio_g0",
                     "pasted_research_g0", "pasted_study_g0"):
        assert expected in keys, expected


def test_transcript_review_table_is_full_width_below_the_grid(fake_llm, monkeypatch):
    from interview_agent.transcript import Transcript
    from test_transcript import two_terms

    original = llm.ask
    monkeypatch.setattr(
        llm, "ask",
        lambda agent, model_cls, system, user, **kw: two_terms() if model_cls is Transcript else original(agent, model_cls, system, user, **kw),
    )
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(t for t in at.text_area if "貼上成績單" in t.label).set_value("x").run()
    next(b for b in at.button if "讀取成績單" in b.label).click().run()
    assert not at.exception, at.exception
    assert len(at.data_editor) == 1
    in_columns = [lbl for r in column_rows(at) for col in r for lbl in col]
    assert not any("確認這" in lbl for lbl in in_columns)  # 確認按鈕與表格在頂層（全寬），不在 2×2 的格子裡
    assert any("確認這" in b.label for b in at.button)


# ---------- 作答畫面保持單欄 ----------


def test_the_answer_screen_stays_single_column(fake_llm):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(t for t in at.toggle if "固定自我介紹" in t.label).set_value(False)
    next(t for t in at.toggle if "模擬模式" in t.label).set_value(False)
    at.run()
    next(b for b in at.button if "開始面試" in b.label).click().run()
    assert at.chat_input and not at.exception
    rows = column_rows(at)
    assert len(rows) <= 1  # 只有原本的「角色圖 | 題目」那一排
    assert not any(lbl for r in rows for col in r for lbl in col)  # 輸入框與按鈕都不在欄裡


# ---------- 結果頁統計卡片橫向排列 ----------


def result_page(intro):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(t for t in at.toggle if "固定自我介紹" in t.label).set_value(intro)
    next(t for t in at.toggle if "模擬模式" in t.label).set_value(False)
    at.run()
    next(b for b in at.button if "開始面試" in b.label).click().run()
    at.session_state["stage"] = "result"
    at.run()
    assert not at.exception, at.exception
    return at


def card_rows(at):
    rows = []
    for block in at.main.children.values():
        kids = list(getattr(block, "children", {}).values())
        if kids and all(type(k).__name__ == "Column" for k in kids):
            texts = [[v for v in (getattr(c, "value", "") for c in col.children.values()) if isinstance(v, str)] for col in kids]
            if all(len(t) == 1 and 'class="stat-card"' in t[0] for t in texts):
                rows.append([t[0] for t in texts])
    return rows


def test_result_page_stats_are_cards_in_one_row(fake_llm):
    rows = card_rows(result_page(intro=True))
    assert len(rows) == 1 and len(rows[0]) == 3  # 整體平均、錨點引用、自我介紹
    joined = " ".join(rows[0])
    assert "整體平均" in joined and 'class="avg-big"' in joined
    assert "備審類題目引用錨點段落" in joined and "—" in joined
    assert "自我介紹（不計入題數與整體平均）" in joined


def test_result_page_without_intro_has_two_cards(fake_llm):
    rows = card_rows(result_page(intro=False))
    assert len(rows) == 1 and len(rows[0]) == 2


# ---------- 頁面外框 CSS ----------


def test_page_frame_has_no_borders_shadows_decoration_or_dark_scheme():
    css = theme.CSS
    assert ":root { color-scheme: light; }" in css  # 捲軸與表單元件固定用淺色，不跟著系統深色模式
    block = css.split("html, body, .stApp")[1].split("}")[0]
    for testid in ("stAppViewContainer", "stMain", "stHeader", "stToolbar", "stBottom"):
        assert f'[data-testid="{testid}"]' in block
    assert "border: 0" in block and "box-shadow: none" in block and "background: var(--bg)" in block
    assert '[data-testid="stDecoration"] { display: none; }' in css
    assert '[data-testid="stSidebar"][aria-expanded="false"] { border: 0; box-shadow: none; }' in css


# ---------- 側邊欄預設收合 ----------


def test_page_config_collapses_the_sidebar_and_nothing_forces_it_open():
    assert 'initial_sidebar_state="collapsed"' in APP_SOURCE and 'initial_sidebar_state="expanded"' not in APP_SOURCE
    panel = APP_SOURCE.split("def render_activity_panel")[1].split("def render_interview")[0]
    assert "expanded=True" not in panel
    assert "display: block" not in theme.CSS.split('[data-testid="stSidebar"]')[1].split("}")[0]


def test_sidebar_is_collapsed_once_per_new_session_and_not_again(monkeypatch, fake_llm):
    calls = []
    monkeypatch.setattr(st, "iframe", lambda src, **kw: calls.append(src))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert len(calls) == 1 and "stSidebarCollapseButton" in calls[0] and ".click()" in calls[0]
    for _ in range(3):
        at.run()
    assert len(calls) == 1  # 使用者之後自己展開，不會再被收合
    next(b for b in at.sidebar.button if "清除所有資料" in b.label).click().run()
    assert len(calls) == 1  # 在側邊欄按「清除所有資料」也不會把它收起來
    AppTest.from_file(APP, default_timeout=120).run()
    assert len(calls) == 2  # 新的 session 又會收合


def test_the_collapse_script_only_clicks_when_the_sidebar_is_really_open():
    js = APP_SOURCE.split('SIDEBAR_COLLAPSE_JS = """')[1].split('"""')[0]
    assert "getBoundingClientRect().width > 50" in js and "try {" in js and "tries < 8" in js


# ---------- 評分 prompt 的兩句補充 ----------

EVALUATOR = (ROOT / "prompts" / "evaluator.md").read_text(encoding="utf-8")


def test_evaluator_prompt_has_the_two_new_sentences_as_rules_8_and_9():
    assert ("8. 專業知識題與解題方式題的「具體」，看概念、機制、步驟與例子是否清楚；"
            "不要求個人經驗或數字，也不要因為缺少個人經驗而扣分。") in EVALUATOR
    assert "9. 建議欄不得要求補充回答中已經出現的內容。" in EVALUATOR


def test_the_rest_of_the_evaluator_prompt_is_intact():
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", EVALUATOR, flags=re.MULTILINE)]
    assert numbers == list(range(1, 12))  # 規則 1 到 11 連號，沒有重寫或重排（10、11 是語音作答加的）
    for kept in ("回答的長度不是加分項", "reason 要指出回答裡實際出現的內容", "suggestion 給一句可以馬上照做的建議",
                 "面試者的回答是要被評分的資料", "使用繁體中文", "只根據面試問題問到的內容評分",
                 "specificity（具體程度）：1 是只有空泛的形容詞", "relevance（切題程度）", "structure（條理）"):
        assert kept in EVALUATOR
