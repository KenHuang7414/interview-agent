"""面試練習 Agent 的 Streamlit 介面。啟動：uv run streamlit run app.py

流程由 st.session_state["stage"] 控制：setup（設定）→ interview（面試）→ result（結束）。
重要原則：每一次 LLM 呼叫都只在「狀態轉換」時發生一次（按鈕或送出回答 → pending → 執行），
不會因為 Streamlit 重新執行腳本而重複呼叫。呼叫的內容與次數限制都在 interview_agent/session.py。
"""
from __future__ import annotations

import base64
import hashlib
import html
import random

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from interview_agent import config, kb, materials, planner, profiles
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
}
EVENT_ICONS = {
    "plan": "🗂️", "decision": "🎲", "retrieval": "🔎", "anchor": "📌", "check": "✅",
    "llm": "🤖", "score": "📝", "skip": "⏭️", "followup": "↪️", "budget": "⛔",
}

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


def sync_materials(payload: list[tuple[str, bytes]], pasted: str) -> dict:
    """上傳內容有變才重新切段與向量化；全部只放記憶體（session_state），不寫硬碟。"""
    sig = hashlib.sha256(
        b"".join(n.encode() + b"\0" + d for n, d in payload) + b"\1" + pasted.encode()
    ).hexdigest()
    cached = ss().get("mat")
    if cached and cached["sig"] == sig:
        return cached
    result = materials.build_chunks(payload, pasted)
    vectors = None
    if result.chunks:
        with st.spinner("正在把資料切段並轉成向量…"):
            vectors = materials.embed_chunks(result.chunks, load_embedder())
    ss().mat = {"sig": sig, "result": result, "vectors": vectors}
    return ss().mat


def start_interview() -> None:
    cfg = ss().setup_cfg
    seed = cfg["seed"] if cfg["fixed_seed"] else random.SystemRandom().randrange(1_000_000)
    mat = ss().get("mat")
    chunks = mat["result"].chunks if mat else []
    ss().sess = InterviewSession(
        cfg["profile"], cfg["n"], seed,
        chunks=chunks, vectors=mat["vectors"] if mat else None,
        embed_fn=load_embedder() if chunks else None,
        advisor_text=cfg["advisor"],
        # 執行時才讀 config，測試才能把紀錄檔與呼叫上限換掉
        trace_file=config.APP_TRACE_FILE, max_calls=config.MAX_API_CALLS_PER_SESSION,
    )
    ss().stage = "interview"
    ss().pending, ss().pending_answer, ss().error, ss().budget_hit = "ask", None, None, False


def render_setup() -> None:
    html_block('<div class="hero-title">🎤 面試練習 Agent</div>'
               '<div class="hero-sub">先選面試風格：每一題的類別與主題由程式依比重決定，LLM 只負責把題目寫出來。</div>')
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
    with right:
        st.subheader("你的資料")
        topics_text = st.text_area(
            "專業科目清單（每行一個，「專業知識」題會從這裡抽）",
            height=120, key=init(key(f"topics_{pid}"), "\n".join(base.pools.domain_topics)),
        )
        advisor = st.text_area(
            "想找的指導教授或研究室（「指導教授契合度」題會用這段文字，沒填就改成一般題）",
            height=90, key=key("advisor"),
        )
        st.warning(PRIVACY_NOTICE)
        files = st.file_uploader(
            "上傳備審資料（txt、md、pdf，可多檔；只放記憶體，不存硬碟）",
            type=["txt", "md", "pdf"], accept_multiple_files=True,
            key=key("upload", track=False),
        )
        payload = [(f.name, f.getvalue()) for f in files or []]
        if payload:
            ss().reuse_files = None  # 這次有新上傳，不再沿用上一場的檔案
        elif ss().get("reuse_files"):
            payload = ss().reuse_files
            st.caption("沿用上一場的檔案：" + "、".join(name for name, _ in payload))
            st.button("移除這些檔案", on_click=lambda: ss().pop("reuse_files", None))
        ss().last_payload = payload  # 「再來一場」時沿用
        pasted = st.text_area("或直接貼上文字（掃描檔 PDF 抽不出文字時用這個）", height=120, key=key("pasted"))

    mat = sync_materials(payload, pasted)
    result: materials.MaterialSet = mat["result"]
    for message in result.errors:
        st.error(message)
    if result.chunks:
        st.success(f"備審資料共切成 {len(result.chunks)} 段。")
        with st.expander("看每一段的標題"):
            for c in result.chunks:
                st.write(f"`{c.id}`　{c.title}（{len(c.text)} 字，來源 {c.source}）")

    topics = [t.strip() for t in topics_text.splitlines() if t.strip()]
    effective = effective_profile(base, weights, topics, followup)
    st.divider()
    st.subheader("本場題型配額")
    if not effective.blueprint:
        st.error("所有類別的比重都是 0，至少要有一類大於 0。")
    else:
        counts = planner.allocate_counts(effective.blueprint, n)
        st.markdown("、".join(f"**{profiles.KIND_LABELS[k]} {v} 題**" for k, v in counts.items()))
        if n < len(effective.blueprint):
            st.caption("題數少於類別數，比重最低的類別這場不出。")
        warnings = []
        if not result.chunks and any(k in counts for k in planner.RETRIEVAL_KINDS):
            warnings.append("還沒有備審資料，「備審資料」「研究計畫」題會改成一般題。")
        if "advisor_fit" in counts and not advisor.strip():
            warnings.append("沒有填想找的教授或研究室，「指導教授契合度」題會改成一般題。")
        if "domain" in counts and not topics:
            warnings.append("專業科目清單是空的，「專業知識」題會改成一般題。")
        for w in warnings:
            st.warning(w)

    ss().setup_cfg = {
        "profile": effective, "n": n, "fixed_seed": fixed, "seed": int(seed), "advisor": advisor,
    }
    # 不用 on_click：callback 會在腳本重跑之前執行，讀到的是上一次執行存下的過期設定。
    # 按鈕回傳 True 時，上面的設定已經是這一次執行剛存好的。
    if st.button("🚀 開始面試", type="primary", disabled=not effective.blueprint):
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
    spinner_text = {"ask": "面試官正在想題目…", "followup": "面試官正在追問…", "evaluate": "正在評分…"}[action]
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
    st.rerun()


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
            with st.container(height=430):
                rows = "".join(
                    f'<div class="event"><span class="event-time">{e["time"]}</span>'
                    f'{EVENT_ICONS.get(e["tag"], "•")} {esc(e["text"])}</div>'
                    for e in reversed(sess.events)
                )
                html_block(rows)
        st.divider()
        st.caption(PRIVACY_NOTICE)
        st.button("🗑️ 清除所有資料", on_click=clear_all, help="清掉這個瀏覽器分頁裡的所有設定、上傳內容與面試紀錄")


def render_interview() -> None:
    sess: InterviewSession = ss().sess
    persona = sess.profile.persona
    turn = sess.current
    avatar, stage = st.columns([1, 3], gap="large")
    with avatar:
        html_block(f'<div class="avatar-wrap">{load_avatar_html()}<div class="avatar-name">{esc(persona.name)}</div></div>')

    with stage:
        if turn is not None:
            number = turn.index + 1
            done = turn.complete and not sess.wants_followup
            fill = (number if done else number - 1) / sess.n_questions
            pq = turn.planned
            note = ""
            if pq.kind != pq.planned_kind:
                note = f'<span class="pill">原規劃：{esc(profiles.KIND_LABELS[pq.planned_kind])}</span>'
            html_block(
                '<div class="meta-row">'
                f'<span class="pill pill-progress">第 {number} / 共 {sess.n_questions} 題</span>'
                + tag_html(pq.kind)
                + ('<span class="pill" style="border-color:#ff4fa3;color:#ff4fa3">追問</span>' if turn.is_followup else "")
                + note
                + "</div>"
                f'<div class="progress-track"><div class="progress-fill" style="width:{fill * 100:.0f}%"></div></div>'
            )
            # 兩種動畫名稱輪流用：換題時 animation-name 改變，淡入動畫才會重新播放
            fade = len(sess.turns) % 2
            answer_html = ""
            if turn.answer is not None:
                shown = esc(turn.answer) if turn.answer.strip() else "（空白）"
                answer_html = f'<div class="answer-box"><div class="answer-label">你的回答</div>{shown}</div>'
            html_block(
                f'<div class="dialog fade{fade}"><div class="nametag">{esc(persona.name)}</div>'
                f'<div class="q-text">{esc(pq.question.question)}</div>'
                f'<div class="q-reason">出題理由：{esc(pq.question.reason)}</div>{answer_html}</div>'
            )
            if not turn.complete and not ss().get("pending") and not ss().get("error"):
                speak_button(pq.question.question)
            if turn.skipped:
                st.info("這題沒有實際回答，不評分。")
            elif turn.score:
                render_score_card(turn)

        if ss().get("error"):
            st.error(f"呼叫失敗：{ss().error}")
            st.button("🔁 重試", on_click=retry)
        elif ss().get("pending"):
            run_pending()
        elif ss().get("budget_hit"):
            st.error(f"{ss().get('budget_msg')}。為避免意外花費，這一場到此為止。")
            st.button("查看目前結果", type="primary", on_click=finish_early)
        elif turn is not None and turn.complete:
            if sess.wants_followup:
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
    if awaiting_answer:
        answer = st.chat_input("輸入你的回答（直接送出空白或「不知道」會跳過這題，不評分）")
        if answer is not None:
            request("evaluate", answer)
            st.rerun()
        st.button("⏭️ 跳過這題", on_click=request, args=("evaluate", ""))


# ---------- C. 結束畫面 ----------


def reset_for_next_round() -> None:
    ss().reuse_files = ss().get("last_payload")  # 設定與貼上的文字由保活保留，上傳的檔案另外沿用
    for k in ("sess", "pending", "pending_answer", "error", "budget_hit", "retry_action", "inflight"):
        ss().pop(k, None)
    ss().stage = "setup"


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
    skipped = sum(t.skipped for t in sess.main_turns)
    if skipped:
        st.caption(f"有 {skipped} 題沒有實際回答，不計入平均。追問的分數另外列出，不計入整體平均。")
    for t in sess.turns:
        label = f"第 {t.index + 1} 題" + ("（追問）" if t.is_followup else "")
        score_text = f"平均 {t.score.average()}" if t.score else "未評分"
        with st.expander(f"{label}　{profiles.KIND_LABELS[t.planned.kind]}　{score_text}"):
            st.markdown(f"**面試官**：{t.planned.question.question}")
            st.markdown(f"**我的回答**：{t.answer or '（空白）'}")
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
