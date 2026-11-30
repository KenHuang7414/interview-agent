"""語音作答的狀態轉換與紀錄欄位。不依賴 streamlit，也不載入 faster-whisper：轉文字的函式由呼叫端傳進來，
測試時用假的。

流程（每一題各自一份，換題就重來）：
    等待中 --錄音完成--> 轉文字中 --有文字--> 確認中 --確認送出--> 等待中（文字交給原本的送出流程）
                          |                    └--重錄--> 等待中
                          ├--空字串--> 等待中（提示「沒有聽到內容」）
                          └--例外--> 等待中，而且這一場改成只能打字

隱私：音訊只在 TRANSCRIBING 階段留在記憶體，轉完（不管成功或失敗）立刻丟掉；
紀錄欄位只有長度、字數與代碼，不含轉出的文字與送出的文字。
"""
from __future__ import annotations

import difflib
import io
import wave
from dataclasses import dataclass
from typing import Callable

from . import config

WAITING, TRANSCRIBING, CONFIRMING = "waiting", "transcribing", "confirming"

EMPTY_NOTICE = "沒有聽到內容，請重錄或改用打字"
NOT_INSTALLED_NOTICE = "語音輸入沒有安裝（缺少 faster-whisper），這一場只能打字。"

# 寫進 traces/app.jsonl 的語音欄位（只有數字與代碼）
VOICE_TRACE_KEYS = (
    "input_mode", "audio_seconds", "speech_seconds", "stt_seconds", "stt_model",
    "transcribed_chars", "submitted_chars", "edited_chars",
)


@dataclass
class VoiceState:
    turn_key: int = 0  # 目前是第幾個回合（InterviewSession.turns 的長度）；和 recordings 一起組成錄音元件的 key
    phase: str = WAITING
    recordings: int = 0  # 這一題錄音（或重錄、取消）的次數；換新的 key，錄音元件就會清空
    audio: bytes | None = None  # 只在轉文字中存在
    text: str = ""  # 轉出的文字（確認中）
    audio_seconds: float = 0.0
    speech_seconds: float = 0.0
    stt_seconds: float = 0.0
    model: str = ""
    notice: str = ""  # 等待中時顯示的一行提示（沒有聽到內容等）
    available: bool = True
    unavailable_reason: str = ""  # 不能用語音時顯示的一行提示
    last: dict | None = None  # 最近一次轉文字的長度與模型，給「程式決策紀錄」那一行用（沒有內容）

    @property
    def widget_key(self) -> str:
        return f"voice_audio_{self.turn_key}_{self.recordings}"


@dataclass(frozen=True)
class Submission:
    text: str  # 使用者確認（可能修改過）的文字，交給原本的送出流程
    trace: dict  # 要寫進紀錄的欄位：沒有任何文字


def new_state(turn_key: int = 0) -> VoiceState:
    return VoiceState(turn_key=turn_key)


def sync_turn(state: VoiceState, turn_key: int) -> VoiceState:
    """換題了：丟掉上一題沒做完的錄音與文字，從等待中重新開始（能不能用語音的判斷與最近一次紀錄保留）。"""
    if state.turn_key != turn_key:
        state.turn_key, state.phase, state.recordings = turn_key, WAITING, 0
        state.audio, state.text, state.notice = None, "", ""
    return state


def wav_seconds(audio_bytes: bytes) -> float:
    """從 wav 檔頭算錄音長度（st.audio_input 輸出 wav）；讀不出來就回傳 0。只用來預估等待時間。"""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def estimate_seconds(audio_seconds: float, model: str) -> int:
    """預估轉文字要幾秒 = 錄音秒數 × 倍率（倍率見 config.STT_REALTIME_RATIO 的說明）。至少 1 秒。"""
    ratio = config.STT_REALTIME_RATIO.get(model, max(config.STT_REALTIME_RATIO.values()))
    return max(1, round(audio_seconds * ratio))


def begin_transcription(state: VoiceState, audio_bytes: bytes | None) -> bool:
    """等待中 → 轉文字中。沒有錄音、不能用語音、或不在等待中時不動作，回傳 False。"""
    if state.phase != WAITING or not state.available or not audio_bytes:
        return False
    state.phase, state.audio, state.notice = TRANSCRIBING, bytes(audio_bytes), ""
    return True


def mark_unavailable(state: VoiceState, reason: str) -> VoiceState:
    """語音不能用了（沒安裝、模型載入失敗、轉文字例外）：丟掉音訊，這一場只能打字。"""
    state.available, state.unavailable_reason = False, reason
    state.phase, state.audio, state.text = WAITING, None, ""
    return state


def failure_notice(exc: BaseException) -> str:
    """只放例外的類型名稱：訊息文字可能夾帶不該顯示的內容，音訊內容更不會出現在這裡。"""
    return f"語音輸入暫時不能用（錯誤類型：{type(exc).__name__}），這一場改成只能打字。"


def finish_transcription(state: VoiceState, transcribe: Callable, model, model_name: str) -> VoiceState:
    """轉文字中 → 確認中／等待中。transcribe(audio_bytes, model) 要回傳有 text、audio_seconds、
    speech_seconds、elapsed_seconds 的物件（stt.Transcription）。不論成功與否，音訊都會丟掉。"""
    if state.phase != TRANSCRIBING or state.audio is None:
        return state
    audio, state.audio = state.audio, None
    try:
        result = transcribe(audio, model)
    except Exception as e:  # 不能讓 app 當掉：改成只能打字
        return mark_unavailable(state, failure_notice(e))
    finally:
        del audio
    state.model = model_name
    state.audio_seconds, state.speech_seconds = float(result.audio_seconds), float(result.speech_seconds)
    state.stt_seconds = float(result.elapsed_seconds)
    state.last = {"audio_seconds": state.audio_seconds, "stt_seconds": state.stt_seconds, "model": model_name}
    text = (result.text or "").strip()
    if not text:
        state.phase, state.text, state.notice = WAITING, "", EMPTY_NOTICE
        state.recordings += 1  # 換新的 key，錄音元件清空
        return state
    state.phase, state.text, state.notice = CONFIRMING, text, ""
    return state


def redo(state: VoiceState) -> VoiceState:
    """確認中 → 等待中：丟掉這次的文字，錄音元件換新的 key。"""
    if state.phase == CONFIRMING:
        state.phase, state.text, state.notice = WAITING, "", ""
        state.recordings += 1
    return state


def edit_chars(transcribed: str, submitted: str) -> int:
    """轉出文字與送出文字的差異字數（difflib）：刪掉與新增各算實際字數，取代的部分取較長的那一邊。"""
    total = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, transcribed, submitted, autojunk=False).get_opcodes():
        if tag != "equal":
            total += max(i2 - i1, j2 - j1)
    return total


def typed_trace() -> dict:
    return {"input_mode": "typed"}


def voice_trace(state: VoiceState, submitted: str) -> dict:
    return {
        "input_mode": "voice",
        "audio_seconds": round(state.audio_seconds, 2),
        "speech_seconds": round(state.speech_seconds, 2),
        "stt_seconds": round(state.stt_seconds, 2),
        "stt_model": state.model,
        "transcribed_chars": len(state.text),
        "submitted_chars": len(submitted),
        "edited_chars": edit_chars(state.text, submitted),
    }


def confirm(state: VoiceState, edited_text: str) -> Submission | None:
    """確認中 → 等待中，並把（可能修改過的）文字交出去。不在確認中時回傳 None。
    送出空白或「不知道」的規則由原本的送出流程處理，這裡不另外判斷。"""
    if state.phase != CONFIRMING:
        return None
    submission = Submission(edited_text, voice_trace(state, edited_text))
    state.phase, state.text, state.notice = WAITING, "", ""
    state.recordings += 1
    return submission


def describe_last(last: dict | None) -> str | None:
    """側邊欄「程式決策紀錄」的那一行：只有長度與模型，不含內容。"""
    if not last:
        return None
    return f"語音轉文字：錄音 {last['audio_seconds']:.1f} 秒，轉換 {last['stt_seconds']:.1f} 秒，模型 {last['model']}"
