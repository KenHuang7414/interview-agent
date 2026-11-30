"""作答時間預估：只是依字數換算的估計，不是量測。純函式，不依賴 Streamlit。

換算規則（假設，請用自己念一次計時來校準語速）：
- 中文字（漢字）每個 1 個單位；標點與空白不計。
- 英文單字每個 2 個單位。連續的英文字母與數字算一個單字（所以 "113" 或 "GPT-4" 各算一個單字）。
- 秒數 = 單位數 / 語速（單位 / 秒）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_RATE = 4.5  # 單位 / 秒（估計值）
DEFAULT_LIMIT_SECONDS = 120  # 目標時限，秒（預設值）
ENGLISH_WORD_UNITS = 2
CALIBRATION_NOTE = "預設值是估計，請用自己念一次計時校準"

_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")


def count_units(text: str) -> int:
    """中文字 1 單位、英文單字 2 單位，標點與空白不計。"""
    return len(_CJK.findall(text)) + ENGLISH_WORD_UNITS * len(_WORD.findall(text))


def estimate_seconds(text: str, rate: float = DEFAULT_RATE) -> float:
    if rate <= 0:
        raise ValueError("語速必須大於 0")
    return count_units(text) / rate


@dataclass
class TimeEstimate:
    units: int
    seconds: int  # 四捨五入後的預估秒數
    limit: int
    status: str  # "empty" | "over" | "under" | "exact"
    message: str


def describe(text: str, rate: float = DEFAULT_RATE, limit: int = DEFAULT_LIMIT_SECONDS) -> TimeEstimate:
    """預估約 X 秒，並說明相對於時限是超過、不足還是剛好。訊息最後都註明這只是估計。"""
    units = count_units(text)
    if units == 0:
        return TimeEstimate(0, 0, limit, "empty", "還沒有內容，無法估計時間（這只是估計）。")
    seconds = round(estimate_seconds(text, rate))
    if seconds > limit:
        status, tail = "over", f"超過時限 {limit} 秒 {seconds - limit} 秒"
    elif seconds < limit:
        status, tail = "under", f"不足時限 {limit} 秒 {limit - seconds} 秒"
    else:
        status, tail = "exact", f"剛好是時限 {limit} 秒"
    return TimeEstimate(units, seconds, limit, status, f"預估約 {seconds} 秒，{tail}（這只是估計）。")


# ---------- 語音作答：用實際錄音長度，不用估計 ----------


def describe_recording(audio_seconds: float, limit: int = DEFAULT_LIMIT_SECONDS) -> str:
    """實際錄音長度與上限。超過時沿用「超過時限 N 秒 M 秒」的說法。這是量到的，不是估計。"""
    seconds = round(audio_seconds)
    text = f"錄音 {seconds} 秒 / 上限 {limit} 秒"
    if seconds > limit:
        text += f"，超過時限 {limit} 秒 {seconds - limit} 秒"
    return text + "。"


def measured_rate(text: str, speech_seconds: float) -> float | None:
    """實際語速（單位 / 秒）= 送出文字的單位數 ÷ 說話秒數（扣掉靜音，取自 VAD）。沒有內容或沒有說話時回傳 None。"""
    units = count_units(text)
    if units == 0 or speech_seconds <= 0:
        return None
    return units / speech_seconds


def describe_rate(text: str, speech_seconds: float, configured_rate: float = DEFAULT_RATE) -> str | None:
    rate = measured_rate(text, speech_seconds)
    if rate is None:
        return None
    return f"你的語速約每秒 {rate:.1f} 單位（目前估計值設定為每秒 {configured_rate:g}）。"
