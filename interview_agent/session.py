"""一場面試的流程控制，不依賴 Streamlit。

所有「要不要呼叫模型」的決定都在這裡由程式做：哪一題問什麼類別、錨點是什麼、
有沒有追問、API 用了幾次。App 只負責在使用者按下按鈕時呼叫這裡的方法一次。
"""
from __future__ import annotations

import copy
import json
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from . import config, evaluator, interviewer, kb, planner, profiles, timing, tracing
from .models import Question, Score


class BudgetExceeded(RuntimeError):
    """這一場的 API 呼叫次數已經用完。"""


@dataclass
class Turn:
    index: int  # 第幾題（0 起算）。追問和它的主問題 index 相同
    planned: interviewer.PlannedQuestion
    answer: str | None = None
    score: Score | None = None
    skipped: bool = False  # 空白或「不知道」，沒有呼叫評分
    is_intro: bool = False  # 固定的自我介紹開場：不算在題數、配額與整體平均裡
    input_mode: str = "typed"  # 作答方式："typed"（打字）或 "voice"（語音轉文字後確認）
    voice: dict | None = None  # 語音作答時每題記下的數字（錄音秒數、字數、修改字數…），沒有任何文字內容

    @property
    def is_followup(self) -> bool:
        return self.planned.is_followup

    @property
    def complete(self) -> bool:
        return self.skipped or self.score is not None


def anchor_cited(turn: Turn) -> bool | None:
    """這一題有沒有引用錨點段落。只有檢索類（有引用檢查）的題目才有意義，其他回傳 None。"""
    check = turn.planned.check
    if check is None:
        return None
    return bool(check.get("anchor_cited"))


def anchor_citation_stats(turns) -> tuple[int, int]:
    """回傳 (引用錨點段落的題數, 檢索類題數)，只統計主問題，不含追問。

    檢索類是指出題時規劃為 portfolio 或 research_plan、有做引用檢查的題目。
    引用檢查沒過而降級成一般題的，仍算在總數裡（它沒有引用錨點）。
    沒有備審資料而直接改成一般題的，沒有做引用檢查，不算檢索類。
    """
    checked = [t for t in turns if not t.is_followup and anchor_cited(t) is not None]
    return sum(1 for t in checked if anchor_cited(t)), len(checked)


def format_anchor_citation(cited: int, total: int) -> str:
    """沒有檢索類題目時顯示「—」，不顯示 0 / 0。"""
    return f"{cited} / {total} 題" if total else "—"


INTRO_TEXT = "請先做一個自我介紹。"

INPUT_MODE_LABELS = {"typed": "打字作答", "voice": "語音作答"}


def voice_export(turn: Turn) -> dict | None:
    """語音作答這一題記下的數字（錄音秒數、字數、修改字數…）加上實際語速；打字作答回傳 None。沒有任何文字內容。"""
    if turn.input_mode != "voice" or not turn.voice:
        return None
    data = dict(turn.voice)
    rate = timing.measured_rate(turn.answer or "", data.get("speech_seconds", 0.0))
    data["speech_rate"] = round(rate, 2) if rate is not None else None
    return data


def voice_stats(turns) -> tuple[int, float] | None:
    """(語音作答的題數, 平均每題修改字數)。資料來自這場 session 每題記下的數字，不讀任何紀錄檔。
    有實際回答的語音作答才算（含追問與自我介紹）；沒有語音作答時回傳 None。"""
    voiced = [t for t in turns if t.input_mode == "voice" and t.voice and not t.skipped]
    if not voiced:
        return None
    return len(voiced), round(sum(t.voice.get("edited_chars", 0) for t in voiced) / len(voiced), 1)


def format_voice_stats(stats: tuple[int, float] | None) -> str | None:
    if stats is None:
        return None
    n, mean_edit = stats
    return f"語音作答 {n} 題，平均每題修改 {mean_edit:g} 字"


class InterviewSession:
    def __init__(
        self,
        profile: profiles.Profile,
        n_questions: int,
        seed: int,
        *,
        chunks: list | None = None,
        vectors=None,
        materials: dict | None = None,
        embed_fn=None,
        advisor_text: str = "",
        domain_private: bool = False,
        fixed_counts: dict[str, int] | None = None,
        simulation: bool = False,
        intro: bool = False,
        max_calls: int = config.MAX_API_CALLS_PER_SESSION,
        followup_threshold: float = config.FOLLOWUP_THRESHOLD,
        trace_file: Path | None = config.APP_TRACE_FILE,
        log_text: bool = False,
    ):
        """materials 是 {題型: (段落清單, 向量)}：每種題型只從它對應欄位的段落檢索。

        沒給 materials 但給了 chunks／vectors 時，備審資料與研究計畫兩種題型共用它們（舊的行為）。
        domain_private=True 代表專業題的錨點是成績單的課程：只能顯示，不能寫進紀錄。
        simulation 是模擬模式（畫面在結果頁之前不顯示評分），intro 是固定的自我介紹開場。
        """
        self.profile = profile
        self.seed = seed
        if materials is None:
            materials = {kind: (chunks, vectors) for kind in planner.RETRIEVAL_KINDS} if chunks else {}
        self._materials = materials
        self.chunks = list({c.id: c for cs, _ in materials.values() for c in cs}.values())
        self.vectors = vectors
        self.embed_fn = embed_fn
        self.chunk_by_id = {c.id: c for c in self.chunks}
        self.domain_private = domain_private
        self.fixed_counts = dict(fixed_counts or {})
        self.simulation = simulation
        self.intro = intro
        self.advisor_text = advisor_text
        self.max_calls = max_calls
        self.followup_threshold = followup_threshold
        self.trace_file = trace_file
        self.log_text = log_text
        self.session_id = uuid.uuid4().hex[:8]

        self.plan = planner.plan_session(profile.blueprint, n_questions, seed, self.fixed_counts)
        self.n_questions = len(self.plan)  # 固定題數而沒有其他類別可分時，會比要求的少
        self.planned_counts = Counter(self.plan)
        self.hints = {}
        for item in profile.blueprint:
            self.hints.setdefault(item.kind, item.hint)

        self.anchor_state = planner.AnchorState()
        self.turns: list[Turn] = []
        self.events: list[dict] = []  # 活動面板的內容
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self._event(
            "plan", f"規劃本場題型順序（seed={seed}）：" + " → ".join(
                profiles.KIND_LABELS[k] for k in self.plan
            ),
        )
        self._trace("planner", event="plan", seed=seed, plan=self.plan, n_questions=n_questions)

    # ---------- 紀錄 ----------

    def _event(self, tag: str, text: str) -> None:
        self.events.append({"time": time.strftime("%H:%M:%S"), "tag": tag, "text": text})

    def _trace(self, agent: str, **fields) -> None:
        if self.trace_file is not None:
            tracing.log(trace_file=self.trace_file, agent=agent, session_id=self.session_id, **fields)

    def _on_usage(self, usage: dict) -> None:
        self.input_tokens += usage["input_tokens"]
        self.output_tokens += usage["output_tokens"]
        self._event(
            "llm",
            f"呼叫 #{self.calls} {usage['agent']}（{usage['model']}）："
            f"輸入 {usage['input_tokens']}、輸出 {usage['output_tokens']} tokens，{usage['seconds']} 秒；"
            f"累計 {self.input_tokens + self.output_tokens} tokens",
        )

    def _reserve_call(self, step: str, turn_index: int) -> dict:
        """每次 LLM 呼叫前都要經過這裡：檢查次數上限，並產生寫進紀錄的 meta。"""
        if self.calls >= self.max_calls:
            self._event("budget", f"已達每場 {self.max_calls} 次 API 呼叫上限，停止呼叫")
            raise BudgetExceeded(f"這一場已經呼叫 {self.calls} 次 API，達到上限 {self.max_calls} 次")
        self.calls += 1
        return {
            "meta": {
                "session_id": self.session_id,
                "call_no": self.calls,
                "step": step,
                "turn_index": turn_index,
            },
            "log_text": self.log_text,
            "trace_file": self.trace_file,
            "on_usage": self._on_usage,
        }

    # ---------- 狀態 ----------

    @property
    def main_turns(self) -> list[Turn]:
        """正式題目的主問題：不含追問，也不含固定的自我介紹開場。"""
        return [t for t in self.turns if not t.is_followup and not t.is_intro]

    @property
    def intro_turn(self) -> Turn | None:
        return next((t for t in self.turns if t.is_intro), None)

    @property
    def current(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    @property
    def has_more_questions(self) -> bool:
        return len(self.main_turns) < self.n_questions

    @property
    def wants_followup(self) -> bool:
        """追問由程式決定：平均低於門檻、設定檔允許、而且這一題還沒追問過。不讓模型決定。"""
        t = self.current
        return bool(
            t
            and not t.is_followup
            and not t.is_intro  # 自我介紹不觸發追問
            and t.score is not None
            and self.profile.persona.followup_depth > 0
            and t.score.average() < self.followup_threshold
        )

    @property
    def finished(self) -> bool:
        t = self.current
        return bool(t and t.complete and not self.wants_followup and not self.has_more_questions)

    def asked_questions(self) -> list[str]:
        return [t.planned.question.question for t in self.turns]

    def search_fn(self, kind: str = "portfolio"):
        """這個題型專用的檢索函式：只在它對應欄位的段落裡找。沒有資料就回傳 None。"""
        chunks, vectors = self._materials.get(kind, ([], None))
        if not chunks or vectors is None:
            return None
        return lambda query: kb.search(query, chunks, vectors, k=len(chunks), embed_fn=self.embed_fn)

    def begin_intro(self) -> Turn:
        """固定的自我介紹開場：不呼叫模型出題，不算在題數與配額內。"""
        if self.turns:
            raise RuntimeError("自我介紹只能是第一題")
        q = Question(question=INTRO_TEXT, cited_chunk_ids=[], is_general=True, reason="固定開場")
        pq = interviewer.PlannedQuestion(q, "intro", "intro", planner.Anchor("intro", "intro", INTRO_TEXT))
        turn = Turn(-1, pq, is_intro=True)
        self.turns.append(turn)
        return turn

    # ---------- 狀態轉換（每個方法最多呼叫一次 LLM，由 App 在按鈕或送出時呼叫一次）----------

    def ask_next(self) -> Turn:
        if not self.has_more_questions:
            raise RuntimeError("題目已經問完了")
        if self.current is not None and not self.current.complete:
            raise RuntimeError("上一題還沒回答")
        if self.wants_followup:
            raise RuntimeError("上一題需要先追問")
        index = len(self.main_turns)
        kind = self.plan[index]
        snapshot = copy.deepcopy(self.anchor_state)
        try:
            anchor = planner.choose_anchor(
                kind,
                state=self.anchor_state,
                seed=self.seed,
                hint=self.hints.get(kind, ""),
                pools=self.profile.pools,
                advisor_text=self.advisor_text,
                search_fn=self.search_fn(kind),
                domain_private=self.domain_private,
            )
            self._log_anchor(index, anchor)
            kwargs = self._reserve_call("ask", index)
            pq = interviewer.ask_planned_question(
                anchor.kind, anchor, self.profile.persona, self.asked_questions(), **kwargs
            )
        except Exception:
            self.anchor_state = snapshot  # 失敗時還原，重試會得到同一個錨點
            raise
        self._log_question(index, pq)
        turn = Turn(index, pq)
        self.turns.append(turn)
        return turn

    def submit_answer(self, answer: str, *, input_mode: str = "typed", voice: dict | None = None) -> Turn:
        """input_mode 與 voice 只是記下作答方式與語音的數字；是否評分、怎麼評分的判斷不受影響。"""
        turn = self.current
        if turn is None or turn.complete:
            raise RuntimeError("目前沒有等待回答的題目")
        turn.answer = answer
        turn.input_mode, turn.voice = input_mode, voice
        if evaluator.is_blank_answer(answer):
            turn.skipped = True
            self._event("skip", f"{self.label(turn)}沒有實際回答，由程式判斷不評分，沒有呼叫模型")
            return turn
        kwargs = self._reserve_call("evaluate", turn.index)
        turn.score = evaluator.evaluate(
            turn.planned.question, answer, self.chunk_by_id, input_mode=input_mode, **kwargs
        )
        self._event(
            "score",
            f"{self.label(turn)}評分：具體 {turn.score.specificity}／切題 {turn.score.relevance}"
            f"／條理 {turn.score.structure}，平均 {turn.score.average()}",
        )
        if self.wants_followup:
            self._event(
                "followup",
                f"平均 {turn.score.average()} 低於 {self.followup_threshold}，"
                "且設定檔允許追問：由程式觸發一次追問",
            )
        return turn

    def ask_followup(self) -> Turn:
        if not self.wants_followup:
            raise RuntimeError("目前不需要追問")
        main = self.current
        kwargs = self._reserve_call("followup", main.index)
        pq = interviewer.ask_planned_question(
            main.planned.kind,
            main.planned.anchor,
            self.profile.persona,
            self.asked_questions(),
            followup_of=(main.planned.question.question, main.answer or ""),
            **kwargs,
        )
        self._log_question(main.index, pq)
        turn = Turn(main.index, pq)
        self.turns.append(turn)
        return turn

    # ---------- 活動面板用的紀錄 ----------

    @staticmethod
    def label(turn: Turn) -> str:
        return "自我介紹" if turn.is_intro else f"第 {turn.index + 1} 題"

    def _log_anchor(self, index: int, anchor: planner.Anchor) -> None:
        label = profiles.KIND_LABELS[anchor.kind]
        text = f"第 {index + 1} 題：規劃抽到「{profiles.KIND_LABELS[anchor.planned_kind]}」"
        if anchor.kind != anchor.planned_kind:
            text += f"，改為「{label}」（{anchor.note}）"
        self._event("decision", text)
        if anchor.hits:
            hits = "、".join(f"[{c.id}] {s:.3f}" for c, s in anchor.hits)
            self._event("retrieval", f"檢索「{anchor.text}」→ {hits}；錨點段落 [{anchor.primary_chunk_id}]")
        elif anchor.kind == "advisor_fit":
            self._event("anchor", f"錨點：使用者填的教授或研究室文字（{len(anchor.text)} 字）")
        else:
            self._event("anchor", f"錨點：{anchor.text}")
        if anchor.note and anchor.kind == anchor.planned_kind:
            self._event("anchor", anchor.note)
        self._trace(
            "planner",
            event="anchor",
            turn_index=index,
            planned_kind=anchor.planned_kind,
            kind=anchor.kind,
            chunk_ids=anchor.chunk_ids,
            note=anchor.note,
            **(
                {"anchor_chars": len(anchor.text)}  # 私人內容（教授文字、成績單課名）與檢索關鍵字只記字數
                if anchor.private or anchor.kind in ("advisor_fit", *planner.RETRIEVAL_KINDS)
                else {"anchor": anchor.text}
            ),
        )

    def _log_question(self, index: int, pq: interviewer.PlannedQuestion) -> None:
        who = "追問" if pq.is_followup else "出題"
        if pq.check is not None:
            c = pq.check
            if pq.kind != pq.planned_kind:
                self._event(
                    "check",
                    f"引用檢查未通過（不存在的 id：{c['invalid_ids'] or '無'}；有效引用 {len(c['kept_ids'])} 個）"
                    "→ 題目標為一般題",
                )
            else:
                text = f"引用檢查通過，引用 {', '.join(c['kept_ids'])}"
                if not c.get("anchor_cited", True):
                    text += f"（注意：沒有引用錨點段落 [{pq.anchor.primary_chunk_id}]）"
                self._event("check", text)
        else:
            self._event("check", f"{who}：此類別不需要引用段落，錨點由程式指定")

    # ---------- 結果 ----------

    def actual_counts(self) -> Counter:
        return Counter(t.planned.kind for t in self.main_turns)

    def average(self) -> float | None:
        scores = [t.score.average() for t in self.main_turns if t.score]
        return round(mean(scores), 2) if scores else None

    def anchor_citation(self) -> tuple[int, int]:
        return anchor_citation_stats(self.main_turns)

    def export(self) -> dict:
        cited, total = self.anchor_citation()
        return {
            "session_id": self.session_id,
            "profile": self.profile.name,
            "seed": self.seed,
            "planned_order": self.plan,
            "planned_counts": dict(self.planned_counts),
            "actual_counts": dict(self.actual_counts()),
            "average": self.average(),
            # 備審類（portfolio、research_plan）題目引用到錨點段落的題數；total 為 0 代表沒有這類題目
            "anchor_citation": {"cited": cited, "total": total},
            "api_calls": self.calls,
            "tokens": {"input": self.input_tokens, "output": self.output_tokens},
            "turns": [
                {
                    "number": None if t.is_intro else t.index + 1,  # 自我介紹不編號
                    "intro": t.is_intro,  # 自我介紹不算在題數與整體平均裡
                    "followup": t.is_followup,
                    "kind": t.planned.kind,
                    "planned_kind": t.planned.planned_kind,
                    "question": t.planned.question.question,
                    "cited_chunk_ids": t.planned.question.cited_chunk_ids,
                    "anchor_cited": anchor_cited(t),  # True / False；非檢索類題目為 None
                    "answer": t.answer,
                    "input_mode": t.input_mode,
                    "voice": voice_export(t),  # 語音作答才有：錄音秒數、語速、字數、修改字數；打字為 None
                    "skipped": t.skipped,
                    "score": (
                        {**t.score.model_dump(), "average": t.score.average()} if t.score else None
                    ),
                }
                for t in self.turns
            ],
        }

    def export_json(self) -> str:
        return json.dumps(self.export(), ensure_ascii=False, indent=2)

    def export_markdown(self) -> str:
        e = self.export()
        cited_total = (e["anchor_citation"]["cited"], e["anchor_citation"]["total"])
        lines = [
            f"# 面試練習紀錄（{e['profile']}）",
            "",
            f"- 題數：{self.n_questions}　亂數種子：{e['seed']}　整體平均：{e['average'] if e['average'] is not None else '無'}",
            f"- 備審類題目引用錨點段落：{format_anchor_citation(cited_total[0], cited_total[1])}",
        ]
        voice_line = format_voice_stats(voice_stats(self.turns))
        if voice_line:
            lines.append(f"- {voice_line}")
        lines.append("")
        for t in e["turns"]:
            kind = profiles.KIND_LABELS[t["kind"]]
            if t["intro"]:
                title = "自我介紹（不計入題數與整體平均）"
            else:
                title = f"第 {t['number']} 題" + ("（追問）" if t["followup"] else "") + f"　[{kind}]"
            lines += [f"## {title}", "", f"**面試官**：{t['question']}", ""]
            if t["skipped"]:
                lines += [f"**我的回答**：{t['answer'] or '（空白）'}（沒有實際回答，不評分）", ""]
                continue
            lines += [f"- 作答方式：{INPUT_MODE_LABELS[t['input_mode']]}"]
            v = t["voice"]
            if t["intro"] and v:
                rate = f"{v['speech_rate']:.1f}" if v.get("speech_rate") is not None else "無法計算"
                lines += [f"- 自我介紹錄音 {round(v['audio_seconds'])} 秒，實際語速約每秒 {rate} 單位"]
            lines += ["", f"**我的回答**：{t['answer']}", ""]
            s = t["score"]
            if s:
                lines += [
                    f"- 具體 {s['specificity']}　切題 {s['relevance']}　條理 {s['structure']}　平均 {s['average']}",
                    f"- 理由：{s['reason']}",
                    f"- 建議：{s['suggestion']}",
                    "",
                ]
        return "\n".join(lines)
