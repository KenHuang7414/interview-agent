"""語音轉文字：本機 faster-whisper，音訊只在記憶體裡處理，不寫硬碟，也不送到任何 API。

這個模組不 import streamlit，也不在 import 時載入 faster-whisper（它很慢），方便測試與命令列腳本使用。
解碼用 faster-whisper 內建的 PyAV（wheel 已含 ffmpeg 函式庫），不需要另外安裝系統的 ffmpeg。
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass

# 可選的模型。large-v3-turbo 在目前版本（faster-whisper 1.2.x）是內建別名，
# 對應 Hugging Face 的 mobiuslabsgmbh/faster-whisper-large-v3-turbo。
STT_MODELS = ("small", "large-v3-turbo")
DEFAULT_MODEL = "small"

SAMPLE_RATE = 16000  # faster-whisper 解碼後固定是 16 kHz 單聲道
MIN_AUDIO_SECONDS = 1.0  # 短於這個長度不轉（幾乎一定是誤觸，而且模型會亂編字）
LANGUAGE = "zh"

# 帶入常見資工術語，引導輸出繁體中文與正確的術語拼法。
INITIAL_PROMPT = (
    "以下是繁體中文的研究所口試回答，內容和資訊工程有關。"
    "常見術語：TCP、三向交握、SYN、ACK、CNN、kernel、FGSM、Streamlit、梯度、決策邊界、作業系統、演算法、機器學習。"
)

_converter = None


@dataclass(frozen=True)
class Transcription:
    text: str  # 台灣繁體；沒有內容時是空字串
    audio_seconds: float  # 整段錄音長度
    speech_seconds: float  # 扣掉靜音後的長度（取自 VAD 結果）
    elapsed_seconds: float  # 轉換花的時間（不含載入模型）


def load_model(name: str):
    """載入模型（第一次會從 Hugging Face 下載到本機快取）。CPU、int8。"""
    from faster_whisper import WhisperModel  # 延遲載入：import 這個模組本身不該花好幾秒

    return WhisperModel(name, device="cpu", compute_type="int8")


def to_traditional(text: str) -> str:
    """簡體轉台灣繁體（s2tw：字形轉換，不做詞彙替換）。

    不用 s2twp：它的詞彙轉換會把已經正確的「演算法」變成「演演算法」。
    """
    global _converter
    if _converter is None:
        from opencc import OpenCC

        _converter = OpenCC("s2tw")
    return _converter.convert(text)


def clean_punctuation(text: str) -> str:
    """small 模型有時會輸出「﹑」（小的頓號），換成一般的「、」。全形數字「１」被當標點的情況先不處理，由使用者修改。"""
    return text.replace("﹑", "、")


def _decode(audio_bytes: bytes):
    """從記憶體解碼成 16 kHz 單聲道 float32 陣列。"""
    from faster_whisper import decode_audio

    return decode_audio(io.BytesIO(audio_bytes), sampling_rate=SAMPLE_RATE)


def transcribe(audio_bytes: bytes, model) -> Transcription:
    """把一段錄音轉成文字。

    音訊太短（少於 1 秒）、沒有內容或轉出空字串時，回傳空 text，不丟例外。
    檔案本身壞掉、解碼失敗時才會丟出解碼的例外，讓呼叫端能告訴使用者「這個檔案讀不了」。
    """
    if not audio_bytes:
        return Transcription("", 0.0, 0.0, 0.0)
    audio = _decode(audio_bytes)
    audio_seconds = len(audio) / SAMPLE_RATE
    if audio_seconds < MIN_AUDIO_SECONDS:
        return Transcription("", audio_seconds, 0.0, 0.0)

    start = time.perf_counter()
    segments, info = model.transcribe(
        audio, language=LANGUAGE, vad_filter=True, initial_prompt=INITIAL_PROMPT,
    )
    raw = "".join(seg.text for seg in segments)  # segments 是產生器，要走完才真的轉完
    elapsed = time.perf_counter() - start

    text = clean_punctuation(to_traditional(raw.strip())).strip()
    speech = float(getattr(info, "duration_after_vad", 0.0) or 0.0)
    return Transcription(text, audio_seconds, speech, elapsed)
