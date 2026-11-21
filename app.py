"""面試練習 Agent 的 Streamlit 介面。啟動：uv run streamlit run app.py

流程由 st.session_state["stage"] 控制：setup（設定）→ interview（面試）→ result（結束）。
重要原則：每一次 LLM 呼叫都只在「狀態轉換」時發生一次（按鈕或送出回答 → pending → 執行），
不會因為 Streamlit 重新執行腳本而重複呼叫。呼叫的內容與次數限制都在 interview_agent/session.py。
"""
from __future__ import annotations

import base64
import hashlib
import html
import math
import random
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from interview_agent import availability, config, kb, materials, planner, profiles, timing, transcript
from interview_agent.htmlutil import js_string
from interview_agent.session import BudgetExceeded, InterviewSession, format_anchor_citation

st.set_page_config(page_title="面試練習 Agent", page_icon="🎤", layout="wide")

PRIVACY_NOTICE = "上傳的內容會傳送到 Anthropic API 用來出題，請先去除身分證字號、電話、住址。"
KIND_COLORS = {
    "portfolio": "#00e5ff",
    "research_plan": "#8ea2ff",
    "advisor_fit": "#ff4fa3",
    "domain": "#ffd166",
    "problem_solving": "#5ef2a6",
    "general": "#b8c0e6",
    "intro": "#ffffff",
}
EVENT_ICONS = {
    "plan": "🗂️", "decision": "🎲", "retrieval": "🔎", "anchor": "📌", "check": "✅",
    "llm": "🤖", "score": "📝", "skip": "⏭️", "followup": "↪️", "budget": "⛔",
}
# 模擬模式在結果頁之前，活動面板只能列這些事件（呼叫次數與用量）；題型、錨點、檢索、引用檢查、評分都不能出現
SIMULATION_VISIBLE_TAGS = {"llm", "budget"}

CSS = """
<style>
:root {
  --neon-cyan: #00e5ff;
  --neon-pink: #ff4fa3;
  --ink: #eef0ff;
  --panel: rgba(18, 22, 66, 0.72);
}
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp [data-testid="stMarkdownContainer"] {
  font-family: "Noto Sans TC", "Microsoft JhengHei", "PingFang TC", "Heiti TC", "Segoe UI", system-ui, sans-serif;
}
/* 圖示是用字型畫的，不能被上面的中文字型蓋掉，否則會變成 arrow_right、upload 這種文字 */
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
  font-family: "Material Symbols Rounded", "Material Icons" !important;
}
.stApp {
  background: linear-gradient(135deg, #0a0e2e 0%, #1b1456 48%, #43186b 100%) fixed;
  color: var(--ink);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
  background: rgba(8, 10, 36, 0.78);
  border-right: 1px solid rgba(0, 229, 255, 0.25);
}
h1, h2, h3 { letter-spacing: 0.02em; }
.hero-title {
  font-size: 2rem; font-weight: 800; margin: 0 0 .2rem 0;
  background: linear-gradient(90deg, var(--neon-cyan), var(--neon-pink));
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-sub { color: #b9c0ee; margin-bottom: 1rem; }

/* ===== 舞台 ===== */
.avatar-wrap { text-align: center; padding-top: .5rem; }
.avatar-emoji { font-size: 7.5rem; line-height: 1.1; filter: drop-shadow(0 0 18px rgba(0, 229, 255, .55)); }
.avatar-img {
  width: 100%; max-width: 260px; border-radius: 22px;
  box-shadow: 0 0 28px rgba(0, 229, 255, .45), 0 0 60px rgba(255, 79, 163, .25);
}
.avatar-name { margin-top: .4rem; color: #cfd6ff; font-weight: 600; }
.meta-row { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; margin-bottom: .6rem; }
.pill {
  display: inline-block; padding: .22rem .8rem; border-radius: 999px; font-size: .92rem; font-weight: 600;
  border: 1px solid rgba(255, 255, 255, .25); background: rgba(255, 255, 255, .08);
}
.pill-progress { border-color: var(--neon-cyan); color: var(--neon-cyan); }
.tag { border-width: 1.5px; border-style: solid; }
.progress-track { height: 6px; border-radius: 6px; background: rgba(255, 255, 255, .12); margin-bottom: .9rem; }
.progress-fill { height: 100%; border-radius: 6px; background: linear-gradient(90deg, var(--neon-cyan), var(--neon-pink)); }
.dialog {
  position: relative; padding: 1.5rem 1.6rem 1.3rem; margin-top: 1rem; border-radius: 20px;
  background: var(--panel); backdrop-filter: blur(6px);
  border: 1px solid rgba(0, 229, 255, .45);
  box-shadow: 0 0 26px rgba(0, 229, 255, .22), 0 8px 30px rgba(0, 0, 0, .35);
  animation-duration: .6s; animation-timing-function: ease-out; animation-fill-mode: both;
}
.dialog.fade0 { animation-name: fadeUp0; }
.dialog.fade1 { animation-name: fadeUp1; }
.nametag {
  position: absolute; top: -14px; left: 22px; padding: .18rem 1rem; border-radius: 999px;
  font-weight: 800; font-size: .95rem; color: #0b0e2c;
  background: linear-gradient(90deg, var(--neon-cyan), var(--neon-pink));
  box-shadow: 0 0 14px rgba(0, 229, 255, .5);
}
.q-text { font-size: 1.3rem; line-height: 1.75; color: #ffffff; }
.q-reason { margin-top: .8rem; font-size: .88rem; color: #aab3e8; }
.answer-box {
  margin-top: .9rem; padding: .8rem 1rem; border-radius: 14px;
  background: rgba(255, 79, 163, .10); border: 1px solid rgba(255, 79, 163, .4);
}
.answer-label { font-size: .85rem; color: #ff9cc8; font-weight: 700; margin-bottom: .2rem; }
@keyframes fadeUp0 { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fadeUp1 { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }

/* ===== 評分卡 ===== */
.scorecard {
  margin-top: 1.1rem; padding: 1.2rem 1.4rem; border-radius: 18px; background: var(--panel);
  border: 1px solid rgba(255, 79, 163, .45); box-shadow: 0 0 22px rgba(255, 79, 163, .2);
  animation: fadeUp0 .5s ease-out both;
}
.score-row { display: flex; align-items: center; gap: .8rem; margin: .45rem 0; }
.score-label { width: 4.5rem; font-weight: 600; }
.score-track { flex: 1; height: 14px; border-radius: 10px; background: rgba(255, 255, 255, .12); overflow: hidden; }
.score-fill { height: 100%; border-radius: 10px; }
.lv-high { background: linear-gradient(90deg, #00b8d4, var(--neon-cyan)); }
.lv-mid { background: linear-gradient(90deg, #e0a800, #ffd166); }
.lv-low { background: linear-gradient(90deg, #d81b73, var(--neon-pink)); }
.score-num { width: 2.6rem; text-align: right; font-weight: 800; }
.avg-big { font-size: 2.2rem; font-weight: 800; color: var(--neon-cyan); text-shadow: 0 0 14px rgba(0, 229, 255, .55); }
.score-text { margin-top: .6rem; line-height: 1.7; }
.score-text b { color: var(--neon-pink); }

/* ===== 活動面板與結果 ===== */
.event { font-size: .85rem; line-height: 1.55; padding: .3rem 0; border-bottom: 1px dashed rgba(255, 255, 255, .12); }
.event-time { color: #8791d6; margin-right: .35rem; }
.result-card {
  margin: .5rem 0; padding: .8rem 1rem; border-radius: 14px; background: var(--panel);
  border: 1px solid rgba(255, 255, 255, .15);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: linear-gradient(90deg, #00b8d4, #ff4fa3); color: #0b0e2c; font-weight: 800; border: 0;
  box-shadow: 0 0 16px rgba(0, 229, 255, .4);
}
@media (prefers-reduced-motion: reduce) {
  .dialog, .scorecard { animation: none !important; }
}
</style>
"""


# ---------- 小工具 ----------


def esc(text: str) -> str:
    """LLM 輸出與使用者輸入都要轉義後才能放進 HTML；$ 也轉掉，避免被當成數學式。"""
    return html.escape(text or "").replace("$", "&#36;").replace("\n", "<br>")


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


@st.cache_resource(show_spinner="第一次使用，正在載入向量模型…")
def load_embedder():
    """向量模型只載入一次，所有 session 共用。"""
    kb.embed(["預熱"])
    return kb.embed


@st.cache_resource
def load_avatar_html() -> str:
    path = config.ASSET_DIR / "avatar.png"
    if path.exists():
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<img class="avatar-img" src="data:image/png;base64,{data}" alt="面試官">'
    return '<div class="avatar-emoji">🧑‍🏫</div>'


@st.cache_data
def get_profiles() -> dict[str, profiles.Profile]:
    loaded = profiles.load_profiles()
    # 「自訂」放最後
    return {**{k: v for k, v in loaded.items() if k != "custom"}, **{k: v for k, v in loaded.items() if k == "custom"}}


def ss():
    return st.session_state


def key(name: str, track: bool = True) -> str:
    """設定畫面元件的 key 帶上世代編號，按「清除所有資料」後所有元件都會重新建立。

    track=True 的 key 會被記下來，在面試與結果畫面時保活（見 keep_setup_alive）。
    """
    k = f"{name}_g{ss().get('gen', 0)}"
    if track:
        ss().setdefault("setup_keys", set()).add(k)
    return k


def init(k: str, default):
    """第一次出現時才設定預設值。元件不再另外傳 value，避免和保活的 session_state 打架。"""
    ss().setdefault(k, default)
    return k


def keep_setup_alive() -> None:
    """Streamlit 會丟掉沒有渲染的元件狀態；每次執行都把值寫回去，「再來一場」才不會重置設定。"""
    for k in ss().get("setup_keys", ()):
        if k in ss():
            ss()[k] = ss()[k]


def clear_all() -> None:
    gen = ss().get("gen", 0) + 1
    ss().clear()
    ss().gen = gen
    ss().stage = "setup"


def tag_html(kind: str) -> str:
    color = KIND_COLORS[kind]
    return (
        f'<span class="pill tag" style="color:{color};border-color:{color};background:{color}22">'
        f"{esc(profiles.KIND_LABELS[kind])}</span>"
    )


# ---------- A. 設定畫面 ----------


def effective_profile(base: profiles.Profile, weights: dict[str, int], topics: list[str], followup: bool):
    hints = {item.kind: item.hint for item in base.blueprint}
    blueprint = [
        profiles.BlueprintItem(
            kind=k, label=profiles.KIND_LABELS[k], weight=w,
            hint=hints.get(k) or profiles.DEFAULT_QUERIES.get(k, ""),
        )
        for k, w in weights.items()
        if w > 0
    ]
    pools = base.pools.model_copy(update={"domain_topics": topics})
    persona = base.persona.model_copy(update={"followup_depth": 1 if followup else 0})
    return base.model_copy(update={"blueprint": blueprint, "pools": pools, "persona": persona})


def sync_field(field_key: str, payload: list[tuple[str, bytes]], pasted: str) -> dict:
    """一個上傳欄位：內容有變才重新切段與向量化；全部只放記憶體（session_state），不寫硬碟。"""
    sig = hashlib.sha256(
        b"".join(n.encode() + b"\0" + d for n, d in payload) + b"\1" + pasted.encode()
    ).hexdigest()
    mats = ss().setdefault("mats", {})
    cached = mats.get(field_key)
    if cached and cached["sig"] == sig:
        return cached
    result = materials.build_field_chunks(field_key, payload, pasted)
    vectors = None
    if result.chunks:
        with st.spinner(f"正在把{materials.FIELD_LABELS[field_key]}切段並轉成向量…"):
            vectors = materials.embed_chunks(result.chunks, load_embedder())
    mats[field_key] = {"sig": sig, "result": result, "vectors": vectors}
    return mats[field_key]


def kind_materials(mats: dict) -> dict:
    """{題型: (段落, 向量)}：每種題型只放它對應欄位的段落，沒有資料的題型不放。"""
    out = {}
    for kind, field_keys in materials.KIND_FIELDS.items():
        parts = [mats[f] for f in field_keys if mats[f]["result"].chunks]
        if parts:
            chunks = [c for p in parts for c in p["result"].chunks]
            vectors = parts[0]["vectors"] if len(parts) == 1 else np.vstack([p["vectors"] for p in parts])
            out[kind] = (chunks, vectors)
    return out


def start_interview() -> None:
    cfg = ss().setup_cfg
    seed = cfg["seed"] if cfg["fixed_seed"] else random.SystemRandom().randrange(1_000_000)
    sess = InterviewSession(
        cfg["profile"], cfg["n"], seed,
        materials=cfg["materials"], embed_fn=load_embedder() if cfg["materials"] else None,
        advisor_text=cfg["advisor"], domain_private=cfg["domain_private"], fixed_counts=cfg["fixed_counts"],
        simulation=cfg["simulation"], intro=cfg["intro"],
        # 執行時才讀 config，測試才能把紀錄檔與呼叫上限換掉
        trace_file=config.APP_TRACE_FILE, max_calls=config.MAX_API_CALLS_PER_SESSION,
    )
    ss().sess, ss().timing, ss().stage = sess, cfg["timing"], "interview"
    ss().pending_answer, ss().error, ss().budget_hit = None, None, False
    if cfg["intro"]:  # 固定開場：不呼叫模型出題
        sess.begin_intro()
        ss().pending = None
    else:
        ss().pending = "ask"


def drop_reuse(field_key: str) -> None:
    ss().get("reuse", {}).pop(field_key, None)


def uploaded(field_key: str, types: list[str], multiple: bool = True, help_text: str = ""):
    """一個上傳欄位：檔案、沿用上一場的檔案、貼上文字備案。回傳 ([(檔名, bytes)], 貼上的文字)。"""
    label = materials.FIELD_LABELS[field_key]
    files = st.file_uploader(
        f"上傳{label}（{'、'.join(types)}{'，可多檔' if multiple else ''}；只放記憶體，不存硬碟）",
        type=types, accept_multiple_files=multiple, help=help_text or None,
        key=key(f"upload_{field_key}", track=False),
    )
    if files is None:
        payload = []
    elif isinstance(files, list):
        payload = [(f.name, f.getvalue()) for f in files]
    else:
        payload = [(files.name, files.getvalue())]
    reuse = ss().setdefault("reuse", {})
    if payload:
        reuse.pop(field_key, None)  # 這次有新上傳，不再沿用上一場的檔案
    elif reuse.get(field_key):
        payload = reuse[field_key]
        st.caption("沿用上一場的檔案：" + "、".join(name for name, _ in payload))
        st.button("移除這些檔案", key=key(f"drop_{field_key}", track=False), on_click=drop_reuse, args=(field_key,))
    ss().setdefault("last_payloads", {})[field_key] = payload  # 「再來一場」時沿用
    with st.expander(f"或貼上{label}的文字（備案；掃描檔 PDF 抽不出文字時用這個）"):
        pasted = st.text_area(f"貼上{label}", height=120, key=key(f"pasted_{field_key}"), label_visibility="collapsed")
    return payload, pasted


def _num(value, default: float = 0.0) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(x) else x


def _grade_text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def render_transcript_section(target: str) -> dict:
    """成績單：上傳 → 讀取（一次 API 呼叫，同一份內容只讀一次）→ 驗證警告 → 相關科目表格 → 確認。

    回傳 {"pending": 已選好成績單但還沒確認, "items": 確認後的課程文字（沒確認是 None）, "reason": 停用開始按鈕的原因}。
    """
    store: transcript.TranscriptStore = ss().get("tx_store") or transcript.TranscriptStore(trace_file=config.APP_TRACE_FILE)
    ss().tx_store = store
    st.markdown("**成績單**（必要）")
    st.caption("掃描檔 PDF 會用 Anthropic API 直接讀取。系統會要求忽略姓名與學號；課名、成績不會寫進紀錄。")
    payload, pasted = uploaded(materials.FIELD_TRANSCRIPT, ["pdf"], multiple=False)
    ss().tx_payload = payload
    if payload:
        kind, content, h = "pdf", payload[0][1], transcript.content_key(payload[0][1])
    elif pasted.strip():
        kind, content, h = "text", pasted, transcript.content_key(pasted)
    else:
        return {"pending": False, "items": None, "reason": ""}

    entry = store.get(h)
    if entry is None:
        left = store.max_attempts - store.attempts
        st.info("已選好成績單，還沒有讀取。")
        if st.button(f"讀取成績單（還剩 {left} 次）", disabled=left <= 0, key=key("tx_read", track=False)):
            try:
                with st.spinner("正在讀取成績單…"):
                    store.extract(h, pdf=content if kind == "pdf" else None, text=content if kind == "text" else None)
                ss().tx_error = None
            except (transcript.TranscriptError, transcript.AttemptLimitReached) as e:
                ss().tx_error = str(e)
            st.rerun()
        if ss().get("tx_error"):
            st.error(ss().tx_error)
        return {"pending": True, "items": None, "reason": "已選好成績單但還沒有讀取並確認"}

    t = entry.transcript
    all_rows = transcript.rows(t)
    cand_ids = {r.id for r in transcript.candidate_rows(t)}
    rel = entry.relevance.get(target.strip()) if target.strip() else None
    relevant_ids = rel if rel is not None else cand_ids
    c1, c2 = st.columns([3, 2])
    left = store.max_relevance_attempts - store.relevance_attempts
    with c2:
        st.write("")
        if st.button("標出相關科目", disabled=not target.strip() or left <= 0, key=key("tx_rel", track=False),
                     help=f"只送課名清單與目標系所（不送圖片與成績）；這個瀏覽器還剩 {left} 次"):
            try:
                with st.spinner("正在標出相關科目…"):
                    store.relevant(h, target)
                ss().tx_error = None
            except (transcript.TranscriptError, transcript.AttemptLimitReached) as e:
                ss().tx_error = str(e)
            st.rerun()
    if ss().get("tx_error"):
        st.error(ss().tx_error)
    if rel is None:
        st.caption("還沒有標出相關科目：先列出類別標記不是「通、體、勞」的所有課。填好「目標系所」後按「標出相關科目」。")

    warn_box = st.container()
    rel_sig = transcript.content_key(",".join(sorted(relevant_ids)))[:8]
    edits_all = ss().setdefault("tx_edits", {})
    edits = edits_all.get((h, rel_sig), {})

    def frame(rows_, default_include: bool) -> pd.DataFrame:
        data = []
        for r in rows_:
            inc, credits, grade = edits.get(r.id, (default_include, r.credits, r.grade))
            data.append({"_id": r.id, "納入": inc, "學期": r.term, "課名": r.name, "學分": credits, "成績": grade})
        return pd.DataFrame(data, columns=["_id", "納入", "學期", "課名", "學分", "成績"])

    config_cols = {
        "納入": st.column_config.CheckboxColumn("納入", help="納入的課會成為專業知識題的依據"),
        "學分": st.column_config.NumberColumn("學分", step=0.5),
        "成績": st.column_config.TextColumn("成績", help="數字（0 到 100）或 P"),
    }
    order = ["納入", "學期", "課名", "學分", "成績"]
    main_rows = transcript.sort_rows([r for r in all_rows if r.id in relevant_ids])
    rest_rows = transcript.sort_rows([r for r in all_rows if r.id not in relevant_ids])
    st.markdown(f"**相關科目**（成績由低到高；P 與沒有成績的排最後）共 {len(main_rows)} 門")
    main_edit = st.data_editor(
        frame(main_rows, True), key=key(f"tx_main_{h[:8]}_{rel_sig}", track=False), hide_index=True,
        column_order=order, column_config=config_cols, disabled=["學期", "課名"], num_rows="fixed",
    )
    with st.expander(f"全部課程（其餘 {len(rest_rows)} 門，可以把課加回來）"):
        rest_edit = st.data_editor(
            frame(rest_rows, False), key=key(f"tx_rest_{h[:8]}_{rel_sig}", track=False), hide_index=True,
            column_order=order, column_config=config_cols, disabled=["學期", "課名"], num_rows="fixed",
        )
    current = {}
    for df in (main_edit, rest_edit):
        for rec in df.to_dict("records"):
            current[rec["_id"]] = (bool(rec["納入"]), _num(rec["學分"]), _grade_text(rec["成績"]))
    edits_all[(h, rel_sig)] = current

    # 用「改過之後的」學分與成績重新驗證；不一致只警告，不擋住流程
    edited = t.model_copy(deep=True)
    for r in all_rows:
        _, credits, grade = current.get(r.id, (False, r.credits, r.grade))
        edited.terms[r.term_index].courses[r.course_index].credits = credits
        edited.terms[r.term_index].courses[r.course_index].grade = grade
    checks, issues = transcript.check_transcript(edited)
    with warn_box:
        if issues:
            st.warning("成績單驗證有不一致，請對照原件修正下面表格裡的學分或成績：\n\n" + "\n".join(f"- {i.message}" for i in issues))
        elif any(c.credits_ok is not None or c.average_ok is not None for c in checks):
            st.success("每學期的學分加總與加權平均，都與成績單印出的數字吻合。")

    selected = [replace(r, credits=current[r.id][1], grade=current[r.id][2]) for r in all_rows if current.get(r.id, (False,))[0]]
    sig = transcript.content_key(repr([(r.id, r.credits, r.grade) for r in selected]))
    confirmed = ss().get("tx_confirmed")
    valid = bool(confirmed and confirmed["hash"] == h and confirmed["sig"] == sig)
    if valid:
        st.success(f"已確認：{len(confirmed['items'])} 門課會成為專業知識題的依據。再改表格就需要重新確認。")
        return {"pending": False, "items": confirmed["items"], "reason": ""}
    if st.button(f"✅ 確認這 {len(selected)} 門課", type="primary", key=key("tx_confirm", track=False)):
        ss().tx_confirmed = {"hash": h, "sig": sig, "items": transcript.domain_items(selected)}
        st.rerun()
    return {"pending": True, "items": None, "reason": "成績單還沒有確認：請檢查表格後按「確認」，或移除成績單"}


def render_setup() -> None:
    html_block('<div class="hero-title">🎤 面試練習 Agent</div>'
               '<div class="hero-sub">先選面試風格：每一題的類別與主題由程式依比重決定，LLM 只負責把題目寫出來。</div>')
    t1, t2 = st.columns(2)
    simulation = t1.toggle(
        "模擬模式（全部答完才看評分）", key=init(key("simulation"), True),
        help="開啟時，每題答完只顯示「已收到」；評分、理由、錨點與題型都要到結果頁才會出現。",
    )
    intro = t2.toggle(
        "固定自我介紹開場", key=init(key("intro"), True),
        help="第一題固定是「請先做一個自我介紹。」，不算在題數與配額內，分數另外列出、不計入整體平均。",
    )
    all_profiles = get_profiles()
    pid = st.selectbox(
        "面試風格設定檔", list(all_profiles), format_func=lambda p: all_profiles[p].name, key=key("profile_id")
    )
    base = all_profiles[pid]
    st.info(base.disclaimer)
    if base.sources:
        st.markdown("**來源**\n" + "\n".join(
            f"- [{s.title}]({s.url})" + (f"：{s.note}" if s.note else "") if s.url else f"- {s.title}"
            + (f"：{s.note}" if s.note else "")
            for s in base.sources
        ))
    else:
        st.caption("來源：待補（目前沒有提供任何來源）。")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("題型比重")
        st.caption("拉到 0 表示這一類不出。比重是相對值，系統會換算成題數。")
        base_weights = {item.kind: item.weight for item in base.blueprint}
        weights = {
            k: st.slider(
                profiles.KIND_LABELS[k], 0, 100, key=init(key(f"w_{pid}_{k}"), base_weights.get(k, 0))
            )
            for k in profiles.KINDS
        }
        n = st.slider("題數", 4, 10, key=init(key("n"), 6))
        fixed = st.checkbox("固定亂數種子（同樣設定會得到同樣的題型順序）", key=key("fixed"))
        seed = st.number_input(
            "亂數種子", min_value=0, step=1, disabled=not fixed, key=init(key("seed"), 42)
        )
        followup = st.checkbox(
            f"允許追問（評分平均低於 {config.FOLLOWUP_THRESHOLD} 時，由程式觸發最多一次）",
            key=init(key(f"fu_{pid}"), base.persona.followup_depth > 0),
        )
        with st.expander("進階設定"):
            domain_choice = st.selectbox(
                "專業知識題數", ["不指定"] + list(range(0, 11)), key=init(key("domain_fixed"), "不指定"),
                help="不指定就沿用比重。指定後，專業知識題固定這麼多題，其餘題數依比重分配（種子仍可重現）。",
            )
            topics_text = st.text_area(
                "專業科目清單（備案：沒有成績單時，專業知識題從這裡抽；每行一個）",
                height=100, key=init(key(f"topics_{pid}"), "\n".join(base.pools.domain_topics)),
            )
            r1, r2 = st.columns(2)
            rate = r1.number_input(
                "語速（單位／秒）", min_value=0.5, max_value=20.0, step=0.1, key=init(key("rate"), timing.DEFAULT_RATE),
                help="中文字 1 單位，英文單字 2 單位，標點與空白不計。",
            )
            limit = r2.number_input(
                "目標時限（秒）", min_value=10, max_value=1200, step=10, key=init(key("limit"), timing.DEFAULT_LIMIT_SECONDS)
            )
            st.caption(timing.CALIBRATION_NOTE + "。")
    with right:
        st.subheader("你的資料")
        st.warning(PRIVACY_NOTICE)
        target = st.text_input("目標系所（用來標出成績單裡的相關科目）", key=key("target_dept"))
        tx = render_transcript_section(target)
        st.divider()
        payloads = {}
        for field_key, types in (
            (materials.FIELD_PORTFOLIO, ["txt", "md", "pdf"]),
            (materials.FIELD_RESEARCH, ["txt", "md", "pdf"]),
            (materials.FIELD_STUDY, ["txt", "md", "pdf"]),
        ):
            st.markdown(f"**{materials.FIELD_LABELS[field_key]}**" + {
                materials.FIELD_PORTFOLIO: "（相當於「其他有利審查資料」；書審資料題從這裡出）",
                materials.FIELD_RESEARCH: "（可選；研究計畫題從這裡與讀書計畫出）",
                materials.FIELD_STUDY: "（可選；研究計畫題從這裡與研究計畫出）",
            }[field_key])
            payloads[field_key] = uploaded(field_key, types)
        advisor = st.text_area(
            "想找的指導教授或研究室（「指導教授契合度」題會用這段文字，沒填就改成一般題）",
            height=90, key=key("advisor"),
        )

    mats = {f: sync_field(f, *payloads[f]) for f in payloads}
    for f, m in mats.items():
        for message in m["result"].errors:
            st.error(message)
    with st.expander("看每個欄位切成幾段"):
        for f, m in mats.items():
            chunks = m["result"].chunks
            st.write(f"**{materials.FIELD_LABELS[f]}**：{len(chunks)} 段" + ("" if chunks else "（沒有資料）"))
            for c in chunks:
                page = f"，第 {c.page} 頁" if c.page else ""
                st.write(f"`{c.id}`　{c.title}（{len(c.text)} 字{page}）")

    manual_topics = [t.strip() for t in topics_text.splitlines() if t.strip()]
    domain_items, domain_private = transcript.domain_pool(tx["items"], manual_topics)
    has_domain = bool(domain_items)
    adjusted, notes = availability.apply_availability(
        weights,
        has_portfolio=bool(mats[materials.FIELD_PORTFOLIO]["result"].chunks),
        has_research=bool(mats[materials.FIELD_RESEARCH]["result"].chunks or mats[materials.FIELD_STUDY]["result"].chunks),
        has_domain=has_domain,
    )
    effective = effective_profile(base, adjusted, domain_items, followup)
    fixed_counts = {"domain": int(domain_choice)} if domain_choice != "不指定" and has_domain else {}
    st.divider()
    st.subheader("本場題型配額")
    if not effective.blueprint and not fixed_counts:
        st.error("所有類別的比重都是 0（或這些類別都沒有資料），至少要有一類可以出題。")
    else:
        counts = planner.allocate_counts(effective.blueprint, n, fixed_counts)
        st.markdown("、".join(f"**{profiles.KIND_LABELS[k]} {v} 題**" for k, v in counts.items()))
        if intro:
            st.caption("另有固定的自我介紹開場，不計入題數與配額。")
        if effective.blueprint and n < len(effective.blueprint):
            st.caption("題數少於類別數，比重最低的類別這場不出。")
        for note in notes:
            st.info(note)
        warnings = []
        if domain_choice != "不指定" and not has_domain:
            warnings.append("沒有成績單也沒有科目清單，無法指定專業知識題數。")
        if fixed_counts and fixed_counts["domain"] > len(domain_items):
            warnings.append(f"專業知識題數 {fixed_counts['domain']} 超過可用課程（科目）數 {len(domain_items)}，同一場會重複出現。")
        if fixed_counts and fixed_counts["domain"] > n:
            warnings.append(f"專業知識題數 {fixed_counts['domain']} 超過總題數 {n}，其餘類別這場不出。")
        if "advisor_fit" in counts and not advisor.strip():
            warnings.append("沒有填想找的教授或研究室，「指導教授契合度」題會改成一般題。")
        for w in warnings:
            st.warning(w)

    ss().setup_cfg = {
        "profile": effective, "n": n, "fixed_seed": fixed, "seed": int(seed), "advisor": advisor,
        "materials": kind_materials(mats), "domain_private": domain_private, "fixed_counts": fixed_counts,
        "simulation": bool(simulation), "intro": bool(intro),
        "timing": {"rate": float(rate), "limit": int(limit)},
    }
    can_start = bool(effective.blueprint or fixed_counts) and not tx["pending"]
    if tx["pending"]:
        st.warning(f"暫時不能開始面試：{tx['reason']}。")
    # 不用 on_click：callback 會在腳本重跑之前執行，讀到的是上一次執行存下的過期設定。
    # 按鈕回傳 True 時，上面的設定已經是這一次執行剛存好的。
    if st.button("🚀 開始面試", type="primary", disabled=not can_start):
        start_interview()
        st.rerun()


# ---------- B. 面試畫面 ----------


def request(action: str, answer: str | None = None) -> None:
    """按鈕或送出回答只負責「登記」一個待執行的動作；真正的呼叫在 run_pending，且只執行一次。

    先確認目前的狀態允許這個動作，連按兩次按鈕時第二次會被忽略。
    """
    sess: InterviewSession = ss().sess
    turn = sess.current
    allowed = {
        "ask": (turn is None or turn.complete) and sess.has_more_questions and not sess.wants_followup,
        "followup": sess.wants_followup,
        "evaluate": turn is not None and not turn.complete,
    }[action]
    if ss().get("pending") or ss().get("inflight") or not allowed:
        return
    ss().pending, ss().pending_answer, ss().error = action, answer, None


def retry() -> None:
    action = ss().get("retry_action")
    ss().inflight, ss().error = None, None
    if action:
        ss().pending = action


def finish_early() -> None:
    ss().stage = "result"


def run_pending() -> None:
    """狀態轉換的唯一入口：先把 pending 清掉再呼叫，所以同一個動作不會被重複執行。"""
    sess: InterviewSession = ss().sess
    action = ss().pending
    ss().pending, ss().inflight = None, action
    spinner_text = {
        "ask": "面試官正在想題目…",
        "followup": "面試官正在追問…",
        "evaluate": "已收到，準備下一題…" if sess.simulation else "正在評分…",
    }[action]
    failed = None
    try:
        with st.spinner(spinner_text):
            if action == "ask":
                sess.ask_next()
            elif action == "followup":
                sess.ask_followup()
            else:
                sess.submit_answer(ss().pending_answer or "")
    except BudgetExceeded as e:
        ss().budget_hit = True
        failed = None
        ss().budget_msg = str(e)
    except Exception as e:  # 顯示錯誤，由使用者決定要不要重試，不自動重試
        failed = f"{type(e).__name__}：{e}"
    finally:
        ss().inflight = None
    if failed:
        ss().error, ss().retry_action = failed, action
    elif action == "evaluate" and sess.simulation and not ss().get("budget_hit"):
        continue_after_answer()  # 模擬模式：評分在背後完成，直接進下一題，不顯示任何分數
    st.rerun()


def continue_after_answer() -> None:
    """模擬模式答完一題之後該做什麼，由程式依狀態決定：需要追問就追問，還有題目就出題，否則進結果頁。"""
    sess: InterviewSession = ss().sess
    if ss().get("pending") or ss().get("inflight") or not (sess.current and sess.current.complete):
        return
    if sess.wants_followup:
        ss().pending = "followup"
    elif sess.has_more_questions:
        ss().pending = "ask"
    else:
        ss().stage = "result"


def score_bar(label: str, value: int) -> str:
    level = "lv-high" if value >= 4 else "lv-mid" if value == 3 else "lv-low"
    return (
        f'<div class="score-row"><div class="score-label">{label}</div>'
        f'<div class="score-track"><div class="score-fill {level}" style="width:{value / 5 * 100:.0f}%"></div></div>'
        f'<div class="score-num">{value}</div></div>'
    )


def render_score_card(turn) -> None:
    s = turn.score
    html_block(
        '<div class="scorecard">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline">'
        f"<b>評分</b><span>平均 <span class=\"avg-big\">{s.average()}</span> / 5</span></div>"
        + score_bar("具體程度", s.specificity)
        + score_bar("切題程度", s.relevance)
        + score_bar("條理", s.structure)
        + f'<div class="score-text"><b>理由</b>　{esc(s.reason)}</div>'
        + f'<div class="score-text"><b>建議</b>　{esc(s.suggestion)}</div>'
        "</div>"
    )


def speak_button(text: str) -> None:
    """實驗性：用瀏覽器內建的 speechSynthesis 朗讀題目，找不到中文語音時只顯示提示。"""
    payload = js_string(text)
    page = f"""
<div style="font-family:sans-serif">
  <button id="b" style="padding:6px 14px;border-radius:999px;border:1px solid #00e5ff;background:#0b0e2c;color:#00e5ff;cursor:pointer">🔊 朗讀這題（實驗性）</button>
  <span id="m" style="margin-left:8px;color:#ffd166;font-size:13px"></span>
</div>
<script>
const text = {payload};
const btn = document.getElementById('b'), msg = document.getElementById('m');
btn.onclick = () => {{
  if (!('speechSynthesis' in window)) {{ msg.textContent = '這個瀏覽器不支援朗讀'; return; }}
  const voices = speechSynthesis.getVoices();
  const zh = voices.find(v => v.lang === 'zh-TW') || voices.find(v => v.lang.startsWith('zh'));
  if (!zh) {{ msg.textContent = '找不到中文語音，請到作業系統安裝中文語音'; return; }}
  msg.textContent = '';
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'zh-TW'; u.voice = zh;
  speechSynthesis.speak(u);
}};
</script>
"""
    if hasattr(st, "iframe"):  # 新版 Streamlit 建議用 st.iframe 取代 components.v1.html
        st.iframe(page, height=60)
    else:
        components.html(page, height=60)


def render_activity_panel() -> None:
    sess: InterviewSession | None = ss().get("sess")
    with st.sidebar:
        st.markdown("### 🧭 活動面板")
        if sess is None:
            st.caption("開始面試後，這裡會即時列出程式做的每個決定。")
        else:
            st.progress(min(sess.calls / sess.max_calls, 1.0), text=f"API 呼叫 {sess.calls} / {sess.max_calls}")
            c1, c2 = st.columns(2)
            c1.metric("輸入 tokens", f"{sess.input_tokens:,}")
            c2.metric("輸出 tokens", f"{sess.output_tokens:,}")
            events = sess.events
            hidden = sess.simulation and ss().stage != "result"
            if hidden:  # 模擬模式：到結果頁之前，只列呼叫次數與用量，不列題型、錨點、檢索與評分
                events = [e for e in events if e["tag"] in SIMULATION_VISIBLE_TAGS]
                st.caption("模擬模式：細節要到結果頁才會顯示。")
            with st.container(height=430):
                rows = "".join(
                    f'<div class="event"><span class="event-time">{e["time"]}</span>'
                    f'{EVENT_ICONS.get(e["tag"], "•")} {esc(e["text"])}</div>'
                    for e in reversed(events)
                )
                html_block(rows)
        st.divider()
        st.caption(PRIVACY_NOTICE)
        st.button("🗑️ 清除所有資料", on_click=clear_all, help="清掉這個瀏覽器分頁裡的所有設定、上傳內容與面試紀錄")


def estimate_caption(turn) -> None:
    """答完之後顯示預估時間。只是估計。"""
    if turn.answer and turn.answer.strip():
        cfg = ss().get("timing") or {}
        est = timing.describe(turn.answer, cfg.get("rate", timing.DEFAULT_RATE), cfg.get("limit", timing.DEFAULT_LIMIT_SECONDS))
        st.caption(est.message)


def render_interview() -> None:
    sess: InterviewSession = ss().sess
    persona = sess.profile.persona
    turn = sess.current
    sim = sess.simulation
    avatar, stage = st.columns([1, 3], gap="large")
    with avatar:
        html_block(f'<div class="avatar-wrap">{load_avatar_html()}<div class="avatar-name">{esc(persona.name)}</div></div>')

    with stage:
        if turn is not None:
            pq = turn.planned
            if turn.is_intro:
                progress, fill = "自我介紹", 0.0
            else:
                number = turn.index + 1
                done = turn.complete and not sess.wants_followup
                fill = (number if done else number - 1) / sess.n_questions
                progress = f"第 {number} / 共 {sess.n_questions} 題"
            meta = f'<span class="pill pill-progress">{progress}</span>'
            if not sim:  # 模擬模式不顯示題型、追問標記與原規劃
                meta = (
                    f'<span class="pill pill-progress">{progress}</span>' + tag_html(pq.kind)
                    + ('<span class="pill" style="border-color:#ff4fa3;color:#ff4fa3">追問</span>' if turn.is_followup else "")
                    + (f'<span class="pill">原規劃：{esc(profiles.KIND_LABELS[pq.planned_kind])}</span>'
                       if pq.kind != pq.planned_kind else "")
                )
            html_block(
                f'<div class="meta-row">{meta}</div>'
                f'<div class="progress-track"><div class="progress-fill" style="width:{fill * 100:.0f}%"></div></div>'
            )
            # 兩種動畫名稱輪流用：換題時 animation-name 改變，淡入動畫才會重新播放
            fade = len(sess.turns) % 2
            answer_html = ""
            if turn.answer is not None:
                shown = esc(turn.answer) if turn.answer.strip() else "（空白）"
                answer_html = f'<div class="answer-box"><div class="answer-label">你的回答</div>{shown}</div>'
            reason_html = "" if sim else f'<div class="q-reason">出題理由：{esc(pq.question.reason)}</div>'
            html_block(
                f'<div class="dialog fade{fade}"><div class="nametag">{esc(persona.name)}</div>'
                f'<div class="q-text">{esc(pq.question.question)}</div>{reason_html}{answer_html}</div>'
            )
            if not turn.complete and not ss().get("pending") and not ss().get("error"):
                speak_button(pq.question.question)
            if sim:
                if turn.complete:
                    st.caption("已收到。")
            elif turn.skipped:
                st.info("這題沒有實際回答，不評分。")
            elif turn.score:
                render_score_card(turn)
                estimate_caption(turn)

        if ss().get("error"):
            st.error(f"呼叫失敗：{ss().error}")
            st.button("🔁 重試", on_click=retry)
        elif ss().get("pending"):
            run_pending()
        elif ss().get("budget_hit"):
            st.error(f"{ss().get('budget_msg')}。為避免意外花費，這一場到此為止。")
            st.button("查看目前結果", type="primary", on_click=finish_early)
        elif turn is not None and turn.complete:
            if sim:  # 正常情況下 run_pending 已經接著安排下一步；這裡是被中斷時的後備
                st.button("➡️ 繼續", type="primary", on_click=continue_after_answer)
            elif sess.wants_followup:
                st.warning(
                    f"這題平均 {turn.score.average()}，低於 {sess.followup_threshold}，由程式觸發一次追問。"
                )
                st.button("↪️ 接受追問", type="primary", on_click=request, args=("followup",))
            elif sess.has_more_questions:
                st.button("➡️ 下一題", type="primary", on_click=request, args=("ask",))
            else:
                st.button("🏁 查看結果", type="primary", on_click=finish_early)

    awaiting_answer = (
        turn is not None and not turn.complete
        and not ss().get("pending") and not ss().get("error") and not ss().get("budget_hit")
    )
    if awaiting_answer and turn.is_intro:
        cfg = ss().get("timing") or {}
        rate, limit = cfg.get("rate", timing.DEFAULT_RATE), cfg.get("limit", timing.DEFAULT_LIMIT_SECONDS)
        with stage:
            text = st.text_area("你的自我介紹（寫好後按「送出」；留空送出會跳過）", height=220, key="intro_text")
            st.caption(timing.describe(text, rate, limit).message)
            st.caption(f"語速 {rate:g} 單位/秒、時限 {limit} 秒，可到設定畫面的「進階設定」調整。{timing.CALIBRATION_NOTE}。")
            b1, b2 = st.columns(2)
            if b1.button("送出自我介紹", type="primary"):
                request("evaluate", text)
                st.rerun()
            b2.button("⏭️ 跳過", on_click=request, args=("evaluate", ""))
    elif awaiting_answer:
        answer = st.chat_input("輸入你的回答（直接送出空白或「不知道」會跳過這題，不評分）")
        if answer is not None:
            request("evaluate", answer)
            st.rerun()
        st.button("⏭️ 跳過這題", on_click=request, args=("evaluate", ""))


# ---------- C. 結束畫面 ----------


def reset_for_next_round() -> None:
    # 設定與貼上的文字由保活保留，上傳的檔案另外沿用
    ss().reuse = dict(ss().get("last_payloads", {}))
    for k in ("sess", "pending", "pending_answer", "error", "budget_hit", "retry_action", "inflight", "intro_text"):
        ss().pop(k, None)
    ss().stage = "setup"


def render_turn_detail(t) -> None:
    """一題的題目、回答、預估時間與評分卡。"""
    cfg = ss().get("timing") or {}
    st.markdown(f"**面試官**：{t.planned.question.question}")
    st.markdown(f"**我的回答**：{t.answer or '（空白）'}")
    if t.answer and t.answer.strip():
        st.caption(timing.describe(t.answer, cfg.get("rate", timing.DEFAULT_RATE), cfg.get("limit", timing.DEFAULT_LIMIT_SECONDS)).message)
    if t.score:
        render_score_card(t)
    else:
        st.info("這題沒有評分（沒有實際回答，或已達呼叫上限）。")


def render_result() -> None:
    sess: InterviewSession = ss().sess
    html_block('<div class="hero-title">🏁 練習結束</div>')
    st.caption(
        f"設定檔：{sess.profile.name}　題數：{sess.n_questions}　亂數種子：{sess.seed}"
        "（勾選「固定亂數種子」並填同一個數字，就能重現同樣的題型順序）"
    )

    st.subheader("題型分配：預定 vs 實際")
    labels = [profiles.KIND_LABELS[k] for k in profiles.KINDS]
    actual = sess.actual_counts()
    df = pd.DataFrame(
        {
            "預定分配": [sess.planned_counts.get(k, 0) for k in profiles.KINDS],
            "實際分配": [actual.get(k, 0) for k in profiles.KINDS],
        },
        index=labels,
    )
    df = df[(df["預定分配"] > 0) | (df["實際分配"] > 0)]
    st.bar_chart(df, color=["#00e5ff", "#ff4fa3"], stack=False, horizontal=True)
    st.caption("預定分配是程式依比重算出的題數；實際分配是真正問出的題數。"
               "兩者不同通常是因為資料不足改成一般題，或引用檢查沒通過而降級。")

    avg = sess.average()
    st.subheader("成績")
    st.markdown(
        f'整體平均　<span class="avg-big">{avg if avg is not None else "—"}</span> / 5',
        unsafe_allow_html=True,
    )
    cited, total = sess.anchor_citation()
    st.markdown(
        f"備審類題目引用錨點段落：**{format_anchor_citation(cited, total)}**",
        help="只統計「備審資料」與「研究計畫」題（不含追問）。沒有引用錨點段落的題目不會被降級，只是記錄下來。",
    )
    intro_turn = sess.intro_turn
    if intro_turn is not None:
        st.markdown(
            "自我介紹（不計入題數與整體平均）："
            + (f"**{intro_turn.score.average()}** / 5" if intro_turn.score else "未評分")
        )
    skipped = sum(t.skipped for t in sess.main_turns)
    if skipped:
        st.caption(f"有 {skipped} 題沒有實際回答，不計入平均。追問的分數另外列出，不計入整體平均。")
    for t in sess.turns:
        label = sess.label(t) + ("（追問）" if t.is_followup else "")
        score_text = f"平均 {t.score.average()}" if t.score else "未評分"
        if sess.simulation:  # 模擬模式：評分卡一次全部攤開
            st.markdown(f"#### {label}　{profiles.KIND_LABELS[t.planned.kind]}　{score_text}")
            render_turn_detail(t)
        else:
            with st.expander(f"{label}　{profiles.KIND_LABELS[t.planned.kind]}　{score_text}"):
                st.markdown(f"**面試官**：{t.planned.question.question}")
                st.markdown(f"**我的回答**：{t.answer or '（空白）'}")
                if t.answer and t.answer.strip():
                    cfg = ss().get("timing") or {}
                    st.caption(timing.describe(t.answer, cfg.get("rate", timing.DEFAULT_RATE), cfg.get("limit", timing.DEFAULT_LIMIT_SECONDS)).message)
                if t.score:
                    s = t.score
                    st.markdown(
                        f"具體 {s.specificity}　切題 {s.relevance}　條理 {s.structure}\n\n"
                        f"理由：{s.reason}\n\n建議：{s.suggestion}"
                    )

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ 下載紀錄（Markdown）", sess.export_markdown(), "interview_practice.md", "text/markdown",
                       on_click="ignore")
    c2.download_button("⬇️ 下載紀錄（JSON）", sess.export_json(), "interview_practice.json", "application/json",
                       on_click="ignore")
    c3.button("🔄 再來一場", type="primary", on_click=reset_for_next_round)
    st.caption("紀錄只在你的瀏覽器下載，伺服器不會保存你的回答內容。")


# ---------- 主程式 ----------

html_block(CSS)
keep_setup_alive()
if "stage" not in ss():
    ss().stage = "setup"
render_activity_panel()
{"setup": render_setup, "interview": render_interview, "result": render_result}[ss().stage]()
