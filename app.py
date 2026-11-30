"""面試練習 Agent 的 Streamlit 介面。啟動：uv run streamlit run app.py

流程由 st.session_state["stage"] 控制：setup（設定）→ interview（面試）→ result（結束）。
重要原則：每一次 LLM 呼叫都只在「狀態轉換」時發生一次（按鈕或送出回答 → pending → 執行），
不會因為 Streamlit 重新執行腳本而重複呼叫。呼叫的內容與次數限制都在 interview_agent/session.py。
"""
from __future__ import annotations

import base64
import hashlib
import html
import importlib.util
import math
import random
from dataclasses import replace

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from interview_agent import (
    availability, config, kb, materials, planner, profiles, stt, theme, timing, tracing, transcript, voice,
)
from interview_agent.htmlutil import js_string
from interview_agent.session import (
    INPUT_MODE_LABELS, BudgetExceeded, InterviewSession, format_anchor_citation, format_voice_stats, voice_stats,
)

st.set_page_config(page_title="面試練習 Agent", page_icon="🎤", layout="wide", initial_sidebar_state="collapsed")

PRIVACY_NOTICE = "上傳的內容會傳送到 Anthropic API 用來出題，請先去除身分證字號、電話、住址。"
EVENT_ICONS = {
    "plan": "🗂️", "decision": "🎲", "retrieval": "🔎", "anchor": "📌", "check": "✅",
    "llm": "🤖", "score": "📝", "skip": "⏭️", "followup": "↪️", "budget": "⛔",
}
# 模擬模式在結果頁之前，活動面板只能列這些事件（呼叫次數與用量）；題型、錨點、檢索、引用檢查、評分都不能出現
SIMULATION_VISIBLE_TAGS = {"llm", "budget"}
STT_MODEL_LABELS = {"large-v3-turbo": "large-v3-turbo（較準確，預設）", "small": "small（較快）"}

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


@st.cache_resource(show_spinner="第一次使用要下載語音模型，請稍候")
def load_stt_model(name: str):
    """語音轉文字模型（本機 faster-whisper）：整個 app 只載入一次，所有 session 共用。
    沒安裝 faster-whisper 或載入失敗時會丟例外，由呼叫端改成只能打字。"""
    return stt.load_model(name)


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


SIDEBAR_COLLAPSE_JS = """<script>
(function () {
  var tries = 0;
  function go() {
    try {
      var doc = window.parent.document;
      var sidebar = doc.querySelector('[data-testid="stSidebar"]');
      var button = doc.querySelector('[data-testid="stSidebarCollapseButton"] button');
      if (sidebar && button && sidebar.getBoundingClientRect().width > 50) { button.click(); return; }
    } catch (e) {}
    if (++tries < 8) { setTimeout(go, 300); }
  }
  go();
})();
</script>"""


def collapse_sidebar_once() -> None:
    """Streamlit 會把「使用者展開過側邊欄」記在瀏覽器的 localStorage（stSidebarCollapsed-），下次開啟就是展開，
    st.set_page_config 的 initial_sidebar_state 蓋不過它。每個新 session 的第一次執行，用一小段 JS 把它收回去；
    之後使用者自己展開，就不會再被收合。"""
    if ss().get("sidebar_collapsed_once"):
        return
    ss().sidebar_collapsed_once = True
    if hasattr(st, "iframe"):
        st.iframe(SIDEBAR_COLLAPSE_JS, height=1)
    else:
        components.html(SIDEBAR_COLLAPSE_JS, height=1)


def clear_all() -> None:
    gen = ss().get("gen", 0) + 1
    ss().clear()
    ss().gen = gen
    ss().sidebar_collapsed_once = True  # 「清除所有資料」按鈕在側邊欄裡：按完不要把使用者剛展開的側邊欄收起來
    ss().stage = "setup"


def tag_html(kind: str) -> str:
    color = theme.KIND_COLORS[kind]
    return (
        f'<span class="pill tag" style="color:{color};border-color:{color}">'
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


def new_voice_state(voice_cfg: dict) -> voice.VoiceState:
    """每場面試一份語音狀態；沒安裝 faster-whisper 就一開始改成只能打字。"""
    state = voice.new_state()
    if voice_cfg.get("enabled") and importlib.util.find_spec("faster_whisper") is None:
        voice.mark_unavailable(state, voice.NOT_INSTALLED_NOTICE)
    return state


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
    ss().tx_base = {}  # 離開設定畫面：表格資料下次回來時用最新的勾選與修改重新建立
    ss().voice_cfg, ss().voice = cfg["voice"], new_voice_state(cfg["voice"])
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
        "上傳 PDF" if types == ["pdf"] else f"上傳檔案（{'、'.join(types)}）",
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
    with st.expander("或貼上文字"):
        st.caption("備案：掃描檔 PDF 抽不出文字時，把內容貼在這裡。" if field_key == materials.FIELD_TRANSCRIPT
                   else "備案：不想上傳檔案，或 PDF 抽不出文字時，把內容貼在這裡。")
        pasted = st.text_area(f"貼上{label}", height=120, key=key(f"pasted_{field_key}"), label_visibility="collapsed")
    return payload, pasted


def bump_table_version(h: str) -> None:
    """表格要重新建立（按了三個按鈕之一、或剛判斷完相關度）：版本加一，下次用最新的勾選與修改重新烤進資料。"""
    ver = ss().setdefault("tx_ver", {})
    ver[h] = ver.get(h, 0) + 1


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


def get_tx_store() -> transcript.TranscriptStore:
    store = ss().get("tx_store") or transcript.TranscriptStore(trace_file=config.APP_TRACE_FILE)
    ss().tx_store = store
    return store


def transcript_upload(store: transcript.TranscriptStore):
    """成績單欄位本體（放在 2×2 的格子裡）：上傳、貼上文字、讀取按鈕。

    回傳選好的來源 (種類, 內容, 雜湊)；什麼都沒選回傳 None。成績單一份內容只讀一次（以雜湊快取）。
    """
    payload, pasted = uploaded(
        materials.FIELD_TRANSCRIPT, ["pdf"], multiple=False,
        help_text="掃描檔 PDF 會用 Anthropic API 直接讀取。系統會要求忽略姓名與學號；課名、成績不會寫進紀錄。",
    )
    ss().tx_payload = payload
    if payload:
        kind, content, h = "pdf", payload[0][1], transcript.content_key(payload[0][1])
    elif pasted.strip():
        kind, content, h = "text", pasted, transcript.content_key(pasted)
    else:
        return None
    if store.get(h) is None:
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
    return kind, content, h


def render_transcript_section(target: str, store: transcript.TranscriptStore, h: str) -> dict:
    """成績單讀取之後的確認區（全寬）：相關度判斷 → 驗證警告 → 單一課程表格 → 確認。

    回傳 {"pending": 已選好成績單但還沒確認, "items": 確認後的課程文字（沒確認是 None）, "reason": 停用開始按鈕的原因}。
    """
    entry = store.get(h)
    t = entry.transcript
    all_rows = transcript.rows(t)
    levels = store.cached_relevance(h, target)  # 沒判斷過是 None
    left = store.max_relevance_attempts - store.relevance_attempts
    no_target = not target.strip()
    if st.button("標出相關科目", disabled=no_target or left <= 0, key=key("tx_rel", track=False),
                 help=f"只送課名清單與目標系所（不送圖片與成績）；這個瀏覽器還剩 {left} 次"):
        try:
            with st.spinner("正在標出相關科目…"):
                store.relevant(h, target)
            ss().tx_error = None
            bump_table_version(h)  # 預設勾選變了：表格重新建立（手動改過的勾選保留）
        except (transcript.TranscriptError, transcript.AttemptLimitReached, transcript.TargetRequired) as e:
            ss().tx_error = str(e)
        st.rerun()
    if no_target:
        st.caption("請先填目標系所，才能標出相關科目。")
    if ss().get("tx_error"):
        st.error(ss().tx_error)
    if levels is None:
        st.caption("還沒有判斷相關度：除了類別標記為「" + "、".join(sorted(transcript.EXCLUDED_CATEGORIES))
                   + "」的課，其餘預設全部納入。填好「目標系所」後按「標出相關科目」。")

    # ---- 勾選狀態：只記「和預設不同」的手動勾選；學分與成績的修改另外記；都存在 session_state，重跑不會掉 ----
    overrides_all = ss().setdefault("tx_over", {})
    vals_all = ss().setdefault("tx_vals", {})
    overrides = overrides_all.setdefault(h, {})
    vals = vals_all.setdefault(h, {})
    order_rows = transcript.sort_rows(all_rows)  # 排序只依「抽取出來的」成績，載入時決定一次；勾選與修改都不會讓列跳動

    box = st.container()
    b1, b2, b3 = box.columns(3)
    if b1.button("全部勾選", key=key("tx_all", track=False)):
        overrides_all[h] = {r.id: True for r in all_rows}
        bump_table_version(h)
        st.rerun()
    if b2.button("全部取消", key=key("tx_none", track=False)):
        overrides_all[h] = {r.id: False for r in all_rows}
        bump_table_version(h)
        st.rerun()
    if b3.button("恢復預設", key=key("tx_reset", track=False), help="勾選回到「相關度為高或中才勾」的預設（學分與成績的修改保留）"):
        overrides_all[h] = {}
        bump_table_version(h)
        st.rerun()
    count_box = box.container()
    warn_box = st.container()

    version = ss().setdefault("tx_ver", {}).get(h, 0)
    base_all = ss().setdefault("tx_base", {})
    base = base_all.get((h, version))
    if base is None:  # 這個版本的表格第一次建立：把目前的勾選與修改烤進去，之後同一個版本的資料不再變動
        includes = transcript.selection(order_rows, levels, overrides)
        data = []
        for r in order_rows:
            credits, grade = vals.get(r.id, (r.credits, r.grade))
            lv = transcript.row_level(r, levels)
            data.append({"_id": r.id, "納入": includes[r.id], "學期": r.term, "課名": r.name,
                         "學分": credits, "成績": grade, "相關度": lv if lv else "—"})
        base = pd.DataFrame(data, columns=["_id", "納入", "學期", "課名", "學分", "成績", "相關度"])
        base_all[(h, version)] = base

    edited_df = st.data_editor(
        base, key=key(f"tx_{h[:8]}_{version}", track=False), hide_index=True,
        column_order=["納入", "學期", "課名", "學分", "成績", "相關度"],
        column_config={
            "納入": st.column_config.CheckboxColumn("納入", help="納入的課會成為專業知識題的依據；任何一門都可以自由勾選"),
            "學分": st.column_config.NumberColumn("學分", step=0.5),
            "成績": st.column_config.TextColumn("成績", help="數字（0 到 100）或 P"),
            "相關度": st.column_config.TextColumn("相關度", help="高／中／低（唯讀）。體、勞直接是低。"),
        },
        disabled=["學期", "課名", "相關度"], num_rows="fixed",
        row_height=theme.TABLE_ROW_HEIGHT, height=min(theme.TABLE_ROW_HEIGHT * (len(base) + 1) + 8, 780),
    )
    current = {}
    for rec in edited_df.to_dict("records"):
        current[rec["_id"]] = (bool(rec["納入"]), _num(rec["學分"]), _grade_text(rec["成績"]))
    ss().tx_include = {**ss().get("tx_include", {}), h: {i: c[0] for i, c in current.items()}}
    overrides_all[h] = transcript.overrides_from(all_rows, levels, {i: c[0] for i, c in current.items()})
    vals_all[h] = {r.id: (current[r.id][1], current[r.id][2]) for r in all_rows
                   if (current[r.id][1], current[r.id][2]) != (r.credits, r.grade)}

    n_in, n_all = sum(1 for c in current.values() if c[0]), len(current)
    with count_box:
        st.markdown(f"已納入 **{n_in} / 共 {n_all}** 門")
        if levels is not None:
            n = transcript.count_levels(levels)
            st.caption(f"相關度：高 {n['高']} 門、中 {n['中']} 門、低 {n['低']} 門")

    # 用「改過之後的」學分與成績重新驗證；不一致只警告，不擋住流程
    edited = t.model_copy(deep=True)
    for r in all_rows:
        _, credits, grade = current.get(r.id, (False, r.credits, r.grade))
        edited.terms[r.term_index].courses[r.course_index].credits = credits
        edited.terms[r.term_index].courses[r.course_index].grade = grade
    checks, issues = transcript.check_transcript(edited)
    with warn_box:
        if levels is not None:
            hm, loose = transcript.loose_judgement(levels, len(all_rows))
            if loose:  # 只顯示數字
                st.warning(f"相關度判斷可能過鬆：{hm} / {len(all_rows)} 門被判為高或中（{hm * 100 // len(all_rows)}%，"
                           f"超過 {int(transcript.LOOSE_SHARE * 100)}%）。請自己檢查勾選。")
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
    if st.button(f"✅ 確認這 {len(selected)} 門課", type="primary", key=key("tx_confirm", track=False), width="stretch"):
        ss().tx_confirmed = {"hash": h, "sig": sig, "items": transcript.domain_items(selected)}  # 只有已納入的課
        st.rerun()
    return {"pending": True, "items": None, "reason": "成績單還沒有確認：請檢查表格後按「確認」，或移除成績單"}


def section_title(title: str, hint: str = "") -> None:
    """區塊標題：置中、下方細分隔線。表單內容仍靠左。"""
    html_block(f'<div class="section-title">{esc(title)}</div>' + (f'<div class="section-hint">{esc(hint)}</div>' if hint else ""))


def sub_title(text: str) -> None:
    html_block(f'<div class="sub-title">{esc(text)}</div>')


def field_header(name: str, required: bool, purpose: str) -> None:
    """上傳欄位的標題：欄位名稱、必要或可選、用途。"""
    badge = '<span class="badge badge-required">必要</span>' if required else '<span class="badge badge-optional">可選</span>'
    html_block(f'<div class="field-head"><span class="field-name">{esc(name)}</span>{badge}</div>'
               f'<div class="field-purpose">{esc(purpose)}</div>')


def render_setup() -> None:
    html_block('<div class="hero-title">🎤 面試練習 Agent</div>'
               '<div class="hero-sub">每一題的類別與主題由程式依比重決定，LLM 只負責把題目寫出來。</div>')

    # ---- 1. 面試官設定（左右並排）----
    section_title("面試官設定", "學校風格、目標系所、題數與練習方式")
    all_profiles = get_profiles()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        pid = st.selectbox(
            "面試風格設定檔（學校風格）", list(all_profiles), format_func=lambda p: all_profiles[p].name, key=key("profile_id")
        )
    with c2:
        target = st.text_input("目標系所（用來標出成績單裡的相關科目）", key=key("target_dept"))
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
    c3, c4 = st.columns(2, gap="large")
    with c3:
        n = st.slider("題數", 4, 10, key=init(key("n"), 6))
    with c4:
        simulation = st.toggle(
            "模擬模式（全部答完才看評分）", key=init(key("simulation"), True),
            help="開啟時，每題答完只顯示「已收到」；評分、理由、錨點與題型都要到結果頁才會出現。",
        )
        intro = st.toggle(
            "固定自我介紹開場", key=init(key("intro"), True),
            help="第一題固定是「請先做一個自我介紹。」，不算在題數與配額內，分數另外列出、不計入整體平均。",
        )

    # ---- 2. 資料上傳（2×2 並排；成績單的確認表格需要寬度，放在 2×2 的下面）----
    section_title("資料上傳", "上傳的內容只放在記憶體，不存硬碟")
    st.warning(PRIVACY_NOTICE)
    store = get_tx_store()
    row1, row2 = st.columns(2, gap="large"), st.columns(2, gap="large")
    cells = {materials.FIELD_PORTFOLIO: row1[1], materials.FIELD_RESEARCH: row2[0], materials.FIELD_STUDY: row2[1]}
    with row1[0]:
        field_header("成績單", True, "標出修過的相關科目，作為「專業知識」題的依據；支援掃描檔 PDF。")
        src = transcript_upload(store)
    payloads = {}
    for field_key, types, required, purpose in (
        (materials.FIELD_PORTFOLIO, ["txt", "md", "pdf"], False,
         "相當於「其他有利審查資料」；沒有上傳就不出「備審資料」題。"),
        (materials.FIELD_RESEARCH, ["txt", "md", "pdf"], False,
         "「研究計畫」題的來源之一；研究與讀書計畫都沒有，就不出這類題。"),
        (materials.FIELD_STUDY, ["txt", "md", "pdf"], False,
         "「研究計畫」題的另一個來源；研究與讀書計畫都沒有，就不出這類題。"),
    ):
        with cells[field_key]:
            field_header(materials.FIELD_LABELS[field_key], required, purpose)
            payloads[field_key] = uploaded(field_key, types)
    tx = {"pending": False, "items": None, "reason": ""}
    if src is not None:
        _, _, h = src
        if store.get(h) is None:  # 還沒讀取
            tx = {"pending": True, "items": None, "reason": "已選好成績單但還沒有讀取並確認"}
        else:
            sub_title("成績單科目確認")
            tx = render_transcript_section(target, store, h)
    field_header("想找的指導教授或研究室", False, "「指導教授契合度」題會用這段文字；沒填就改成一般題。")
    advisor = st.text_area("想找的指導教授或研究室", height=90, key=key("advisor"), label_visibility="collapsed")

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

    # ---- 3. 進階設定（預設摺疊）----
    section_title("進階設定", "不需要調整也可以直接開始")
    with st.expander("進階設定", expanded=False):
        sub_title("題型比重")
        st.caption("拉到 0 表示這一類不出。比重是相對值，系統會換算成題數。")
        base_weights = {item.kind: item.weight for item in base.blueprint}
        weights = {
            k: st.slider(
                profiles.KIND_LABELS[k], 0, 100, key=init(key(f"w_{pid}_{k}"), base_weights.get(k, 0))
            )
            for k in profiles.KINDS
        }
        sub_title("專業知識題")
        domain_choice = st.selectbox(
            "專業知識題數", ["不指定"] + list(range(0, 11)), key=init(key("domain_fixed"), "不指定"),
            help="不指定就沿用比重。指定後，專業知識題固定這麼多題，其餘題數依比重分配（種子仍可重現）。",
        )
        topics_text = st.text_area(
            "專業科目清單（備案：沒有成績單時，專業知識題從這裡抽；每行一個）",
            height=110, key=init(key(f"topics_{pid}"), "\n".join(base.pools.domain_topics)),
        )
        sub_title("可重現與追問")
        fixed = st.checkbox("固定亂數種子（同樣設定會得到同樣的題型順序）", key=key("fixed"))
        seed = st.number_input(
            "亂數種子", min_value=0, step=1, disabled=not fixed, key=init(key("seed"), 42)
        )
        followup = st.checkbox(
            f"允許追問（評分平均低於 {config.FOLLOWUP_THRESHOLD} 時，由程式觸發最多一次）",
            key=init(key(f"fu_{pid}"), base.persona.followup_depth > 0),
        )
        sub_title("自我介紹的時間預估")
        rate = st.number_input(
            "語速（單位／秒）", min_value=0.5, max_value=20.0, step=0.1, key=init(key("rate"), timing.DEFAULT_RATE),
            help="中文字 1 單位，英文單字 2 單位，標點與空白不計。",
        )
        limit = st.number_input(
            "自我介紹時限（秒）", min_value=10, max_value=1200, step=10, key=init(key("limit"), timing.DEFAULT_LIMIT_SECONDS)
        )
        st.caption(timing.CALIBRATION_NOTE + "。")
        sub_title("語音作答")
        voice_on = st.toggle(
            "語音作答", key=init(key("voice_enabled"), True),
            help="作答時可以錄音，轉成文字後讓你確認與修改才送出。轉文字在這台電腦上進行，音訊不存檔、不送到任何 API。",
        )
        stt_model = st.selectbox(
            "語音模型", list(STT_MODEL_LABELS), format_func=STT_MODEL_LABELS.get, disabled=not voice_on,
            key=init(key("stt_model"), config.STT_DEFAULT_MODEL),
        )
        st.caption("第一次使用某個模型要先下載（small 約 0.5 GB、large-v3-turbo 約 1.6 GB），之後用本機的快取。")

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

    # ---- 4. 本場題型配額與開始 ----
    section_title("本場題型配額")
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
        "voice": {"enabled": bool(voice_on), "model": stt_model},
    }
    can_start = bool(effective.blueprint or fixed_counts) and not tx["pending"]
    if tx["pending"]:
        st.warning(f"暫時不能開始面試：{tx['reason']}。")
    # 不用 on_click：callback 會在腳本重跑之前執行，讀到的是上一次執行存下的過期設定。
    # 按鈕回傳 True 時，上面的設定已經是這一次執行剛存好的。
    if st.button("🚀 開始面試", type="primary", disabled=not can_start, width="stretch"):
        start_interview()
        st.rerun()


# ---------- B. 面試畫面 ----------


def request(action: str, answer: str | None = None, voice_info: dict | None = None) -> None:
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
    ss().pending_voice = voice_info  # 語音作答的數字（沒有文字）；打字作答為 None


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
                info = ss().get("pending_voice")
                sess.submit_answer(ss().pending_answer or "", input_mode="voice" if info else "typed", voice=info)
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
        f"<span><b>評分</b>　{mode_pill(turn)}</span><span>平均 <span class=\"avg-big\">{s.average()}</span> / 5</span></div>"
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
  <button id="b" style="padding:8px 18px;border-radius:999px;border:1.5px solid {theme.PALETTE['primary']};background:{theme.PALETTE['surface']};color:{theme.PALETTE['primary_hover']};font-size:17px;font-weight:600;cursor:pointer">🔊 朗讀這題（實驗性）</button>
  <span id="m" style="margin-left:8px;color:{theme.PALETTE['warning_text']};font-size:15px"></span>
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
        st.markdown("### 程式決策紀錄")
        if sess is None:
            st.caption("開始面試後，這裡會即時列出程式做的每個決定。")
        else:
            st.progress(min(sess.calls / sess.max_calls, 1.0), text=f"API 呼叫 {sess.calls} / {sess.max_calls}")
            c1, c2 = st.columns(2)
            c1.metric("輸入 tokens", f"{sess.input_tokens:,}")
            c2.metric("輸出 tokens", f"{sess.output_tokens:,}")
            stt_line = voice.describe_last(getattr(ss().get("voice"), "last", None))
            if stt_line:  # 只有長度與模型，不含內容；轉文字在本機進行，不計入上面的 API 呼叫
                st.caption("🎙️ " + stt_line)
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
    """答完之後的時間說明。打字作答是依字數的預估（只是估計）；自我介紹用語音作答時，顯示實際錄音秒數與實際語速。"""
    cfg = ss().get("timing") or {}
    rate, limit = cfg.get("rate", timing.DEFAULT_RATE), cfg.get("limit", timing.DEFAULT_LIMIT_SECONDS)
    if turn.is_intro and turn.input_mode == "voice" and turn.voice and not turn.skipped:
        st.caption(timing.describe_recording(turn.voice["audio_seconds"], limit))
        line = timing.describe_rate(turn.answer or "", turn.voice.get("speech_seconds", 0.0), rate)
        if line:
            st.caption(line)
    elif turn.answer and turn.answer.strip():
        st.caption(timing.describe(turn.answer, rate, limit).message)


def mode_pill(turn) -> str:
    """作答方式的小標籤（語音作答／打字作答）。沒有實際回答（跳過）的題目沒有作答方式。"""
    if turn.skipped:
        return ""
    return f'<span class="pill">{INPUT_MODE_LABELS[turn.input_mode]}</span>'


def log_answer_input(sess: InterviewSession, turn, fields: dict) -> None:
    """每次作答記一行：打字只記 input_mode，語音另外記長度與字數。絕不記轉出或送出的文字。"""
    if sess.trace_file is not None:
        tracing.log(trace_file=sess.trace_file, agent="app", session_id=sess.session_id,
                    event="answer_input", turn_index=turn.index, **fields)


def run_voice_transcription(state: voice.VoiceState, model_name: str) -> None:
    """轉文字中：載入模型（第一次會下載）並轉換。音訊只在記憶體，轉完就丟；任何失敗都改成只能打字。"""
    try:
        model = load_stt_model(model_name)
    except Exception as e:  # 包含沒安裝 faster-whisper（ImportError）與模型下載、載入失敗
        voice.mark_unavailable(state, voice.NOT_INSTALLED_NOTICE if isinstance(e, ImportError) else voice.failure_notice(e))
        return
    wait = voice.estimate_seconds(voice.wav_seconds(state.audio or b""), model_name)
    with st.spinner(f"正在把語音轉成文字，預估約 {wait} 秒…"):
        voice.finish_transcription(state, stt.transcribe, model, model_name)


def render_voice_zone(sess: InterviewSession, turn) -> bool:
    """語音作答區（題目卡下方、輸入框上方）。回傳 True 代表正在「確認中」：原本的輸入框要隱藏，避免從兩個地方送出。"""
    cfg = ss().get("voice_cfg") or {}
    if not cfg.get("enabled"):
        return False
    state = voice.sync_turn(ss().setdefault("voice", new_voice_state(cfg)), len(sess.turns))
    sub_title("語音作答")
    if not state.available:
        st.caption(state.unavailable_reason)
        return False
    if state.phase == voice.TRANSCRIBING:
        run_voice_transcription(state, cfg["model"])
        st.rerun()
    if state.phase == voice.CONFIRMING:
        text_key = key(f"voice_text_{state.turn_key}_{state.recordings}", track=False)
        ss().setdefault(text_key, state.text)  # 每次錄音一個新 key，不會帶到上一次的文字
        edited = st.text_area("轉出的文字（可以直接修改，按「確認送出」才會送出）", height=170, key=text_key)
        if turn.is_intro:  # 自我介紹：用實際錄音長度對照上限，並算出實際語速（打字作答仍用估計）
            t_cfg = ss().get("timing") or {}
            st.caption(timing.describe_recording(state.audio_seconds, t_cfg.get("limit", timing.DEFAULT_LIMIT_SECONDS)))
            rate_line = timing.describe_rate(edited, state.speech_seconds, t_cfg.get("rate", timing.DEFAULT_RATE))
            if rate_line:
                st.caption(rate_line)
            st.caption(f"說話約 {state.speech_seconds:.1f} 秒；轉換花了 {state.stt_seconds:.1f} 秒，模型 {state.model}。")
        else:
            st.caption(
                f"錄音長度 {state.audio_seconds:.1f} 秒（說話約 {state.speech_seconds:.1f} 秒），"
                f"轉換花了 {state.stt_seconds:.1f} 秒，模型 {state.model}。"
            )
        b1, b2 = st.columns(2)
        if b1.button("✅ 確認送出", type="primary", key=key("voice_confirm", track=False)):
            submission = voice.confirm(state, edited)
            if submission is not None:
                log_answer_input(sess, turn, submission.trace)
                info = {k: v for k, v in submission.trace.items() if k != "input_mode"}
                request("evaluate", submission.text, info)  # 之後和打字一樣：評分、追問、模擬模式都由原本的流程處理
                st.rerun()
        if b2.button("🔄 重錄", key=key("voice_redo", track=False)):
            voice.redo(state)
            st.rerun()
        return True
    if state.notice:
        st.warning(state.notice)
    recording = st.audio_input("按一下開始錄音，再按一下停止", sample_rate=16000, key=key(state.widget_key, track=False))
    st.caption("錄音只在這台電腦上轉成文字，轉完會讓你確認與修改；音訊不存檔、不送到任何地方。也可以直接打字。")
    if recording is not None and voice.begin_transcription(state, recording.getvalue()):
        st.rerun()
    return False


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
                    + ('<span class="pill" style="border-color:' + theme.PALETTE["error"] + ';color:' + theme.PALETTE["error_text"] + '">追問</span>' if turn.is_followup else "")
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
            if not render_voice_zone(sess, turn):  # 語音確認中就隱藏原本的輸入框
                text = st.text_area("你的自我介紹（寫好後按「送出」；留空送出會跳過）", height=220, key="intro_text")
                st.caption(timing.describe(text, rate, limit).message)
                st.caption(f"語速 {rate:g} 單位/秒、時限 {limit} 秒，可到設定畫面的「進階設定」調整。{timing.CALIBRATION_NOTE}。")
                b1, b2 = st.columns(2)
                if b1.button("送出自我介紹", type="primary"):
                    log_answer_input(sess, turn, voice.typed_trace())
                    request("evaluate", text)
                    st.rerun()
                b2.button("⏭️ 跳過", on_click=request, args=("evaluate", ""))
    elif awaiting_answer:
        confirming = render_voice_zone(sess, turn)  # 題目卡（上面那一排）的下方，全寬，不放進欄裡
        if not confirming:  # 語音確認中就隱藏輸入框與跳過鈕，避免同時從兩個地方送出
            answer = st.chat_input("輸入你的回答（直接送出空白或「不知道」會跳過這題，不評分）")
            if answer is not None:
                log_answer_input(sess, turn, voice.typed_trace())
                request("evaluate", answer)
                st.rerun()
            st.button("⏭️ 跳過這題", on_click=request, args=("evaluate", ""))


# ---------- C. 結束畫面 ----------


def reset_for_next_round() -> None:
    # 設定與貼上的文字由保活保留，上傳的檔案另外沿用
    ss().reuse = dict(ss().get("last_payloads", {}))
    for k in ("sess", "pending", "pending_answer", "error", "budget_hit", "retry_action", "inflight", "intro_text",
              "voice", "voice_cfg", "pending_voice"):
        ss().pop(k, None)
    ss().stage = "setup"


def planned_vs_actual_chart(df: pd.DataFrame) -> None:
    """預定 vs 實際的長條圖。兩個暖色（深焦糖與琥珀）亮度差大，色盲也分得出來；長條有深色外框與數字標籤；
    圖例與座標軸文字放大。"""
    kinds, series = list(df.index), ["預定分配", "實際分配"]
    data = pd.DataFrame([{"題型": k, "類型": s, "題數": int(df.loc[k, s])} for k in kinds for s in series])
    text_color, bg = theme.PALETTE["text"], theme.PALETTE["bg"]
    base = alt.Chart(data).encode(
        y=alt.Y("題型:N", sort=kinds, axis=alt.Axis(title=None, labelFontSize=19, labelColor=text_color, labelLimit=280,
                                                     ticks=False, domain=False)),
        yOffset=alt.YOffset("類型:N", sort=series),
    )
    bars = base.mark_bar(size=24, stroke=text_color, strokeWidth=1).encode(
        x=alt.X("題數:Q", axis=alt.Axis(title="題數", tickMinStep=1, format="d", labelFontSize=17, titleFontSize=18,
                                         labelColor=text_color, titleColor=text_color, gridColor=theme.PALETTE["border"])),
        color=alt.Color("類型:N", sort=series, scale=alt.Scale(domain=series, range=[theme.CHART_PLANNED, theme.CHART_ACTUAL]),
                        legend=alt.Legend(title=None, orient="top", labelFontSize=19, symbolSize=420, labelColor=text_color)),
    )
    labels = base.mark_text(align="left", dx=8, fontSize=18, fontWeight="bold", color=text_color).encode(
        x="題數:Q", text=alt.Text("題數:Q", format="d"))
    chart = (bars + labels).properties(height=max(130, 74 * len(kinds))).configure_view(strokeWidth=0).configure(background=bg)
    st.altair_chart(chart, theme=None, width="stretch")


def render_turn_detail(t) -> None:
    """一題的題目、回答、預估時間與評分卡。"""
    st.markdown(f"**面試官**：{t.planned.question.question}")
    st.markdown(f"**我的回答**：{t.answer or '（空白）'}")
    estimate_caption(t)
    if t.score:
        render_score_card(t)
    else:
        st.info("這題沒有評分（沒有實際回答，或已達呼叫上限）。")


def stat_cards(cards: list[tuple[str, str]]) -> None:
    """統計卡片橫向排列（窄螢幕 Streamlit 會自動改成直排）。每張卡片是一個 markdown 元素，內含標籤與數值。"""
    for col, (label, value_html) in zip(st.columns(len(cards), gap="medium"), cards):
        col.markdown(
            f'<div class="stat-card"><div class="stat-label">{label}</div><div class="stat-value">{value_html}</div></div>',
            unsafe_allow_html=True,
        )


def render_result() -> None:
    sess: InterviewSession = ss().sess
    html_block('<div class="hero-title">🏁 練習結束</div>')
    st.caption(
        f"設定檔：{sess.profile.name}　題數：{sess.n_questions}　亂數種子：{sess.seed}"
        "（勾選「固定亂數種子」並填同一個數字，就能重現同樣的題型順序）"
    )

    section_title("題型分配：預定 vs 實際")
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
    planned_vs_actual_chart(df)
    st.caption("預定分配是程式依比重算出的題數；實際分配是真正問出的題數。"
               "兩者不同通常是因為資料不足改成一般題，或引用檢查沒通過而降級。")

    avg = sess.average()
    section_title("成績")
    cited, total = sess.anchor_citation()
    cards = [
        ("整體平均", f'<span class="avg-big">{avg if avg is not None else "—"}</span> / 5'),
        ("備審類題目引用錨點段落", format_anchor_citation(cited, total)),
    ]
    intro_turn = sess.intro_turn
    if intro_turn is not None:
        cards.append(("自我介紹（不計入題數與整體平均）",
                      f"{intro_turn.score.average()} / 5" if intro_turn.score else "未評分"))
    stat_cards(cards)
    voice_line = format_voice_stats(voice_stats(sess.turns))  # 資料是這場每題記下的數字，不讀紀錄檔
    if voice_line:
        st.caption("🎙️ " + voice_line)
    st.caption("備審類題目引用錨點段落：只統計「備審資料」與「研究計畫」題（不含追問）。"
               "沒有引用錨點段落的題目不會被降級，只是記錄下來。")
    skipped = sum(t.skipped for t in sess.main_turns)
    if skipped:
        st.caption(f"有 {skipped} 題沒有實際回答，不計入平均。追問的分數另外列出，不計入整體平均。")
    for t in sess.turns:
        label = sess.label(t) + ("（追問）" if t.is_followup else "")
        score_text = f"平均 {t.score.average()}" if t.score else "未評分"
        if sess.simulation:  # 模擬模式：評分卡一次全部攤開
            sub_title(f"{label}　{profiles.KIND_LABELS[t.planned.kind]}　{score_text}")
            render_turn_detail(t)
        else:
            with st.expander(f"{label}　{profiles.KIND_LABELS[t.planned.kind]}　{score_text}"):
                st.markdown(f"**面試官**：{t.planned.question.question}")
                st.markdown(f"**我的回答**：{t.answer or '（空白）'}")
                estimate_caption(t)
                if t.score:
                    s = t.score
                    html_block(f'<div class="meta-row">{mode_pill(t)}</div>')
                    st.markdown(
                        f"具體 {s.specificity}　切題 {s.relevance}　條理 {s.structure}\n\n"
                        f"理由：{s.reason}\n\n建議：{s.suggestion}"
                    )

    st.divider()
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ 下載紀錄（Markdown）", sess.export_markdown(), "interview_practice.md", "text/markdown",
                       on_click="ignore", width="stretch")
    c2.download_button("⬇️ 下載紀錄（JSON）", sess.export_json(), "interview_practice.json", "application/json",
                       on_click="ignore", width="stretch")
    st.button("🔄 再來一場", type="primary", on_click=reset_for_next_round, width="stretch")
    st.caption("紀錄只在你的瀏覽器下載，伺服器不會保存你的回答內容。")


# ---------- 主程式 ----------

html_block(theme.CSS)
keep_setup_alive()
if "stage" not in ss():
    ss().stage = "setup"
if theme.width_css(ss().stage):  # 作答頁比設定頁、結果頁窄
    html_block(theme.width_css(ss().stage))
render_activity_panel()
collapse_sidebar_once()
{"setup": render_setup, "interview": render_interview, "result": render_result}[ss().stage]()
