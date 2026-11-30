"""語音轉文字：用假的 model 物件，不下載模型、不碰網路、不寫硬碟。"""
import io
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from interview_agent import stt

ROOT = Path(__file__).resolve().parent.parent


def wav_bytes(seconds: float, rate: int = 16000) -> bytes:
    """在記憶體裡做一段 440 Hz 的 16-bit 單聲道 wav。"""
    n = int(seconds * rate)
    frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) for i in range(n))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


class FakeModel:
    """記錄呼叫參數，回傳固定的 segments（產生器，和真的一樣要走完才算轉完）與 info。"""

    def __init__(self, texts=("你好，", "我是測試"), after_vad=2.5):
        self.texts, self.after_vad, self.calls = list(texts), after_vad, []

    def transcribe(self, audio, **kwargs):
        self.calls.append({"samples": len(audio), **kwargs})
        segments = (SimpleNamespace(text=t) for t in self.texts)
        return segments, SimpleNamespace(duration=len(audio) / 16000, duration_after_vad=self.after_vad)


# ---------- 回傳欄位 ----------


def test_returns_text_and_the_three_durations():
    model = FakeModel(after_vad=2.5)
    result = stt.transcribe(wav_bytes(3.0), model)
    assert result.text == "你好，我是測試"
    assert result.audio_seconds == pytest.approx(3.0, abs=0.01)  # 整段錄音長度
    assert result.speech_seconds == 2.5  # 取自 VAD 結果
    assert result.elapsed_seconds >= 0.0


def test_calls_the_model_with_chinese_vad_and_the_technical_prompt():
    model = FakeModel()
    stt.transcribe(wav_bytes(2.0), model)
    (call,) = model.calls
    assert call["language"] == "zh" and call["vad_filter"] is True
    for term in ("TCP", "三向交握", "SYN", "ACK", "CNN", "kernel", "FGSM", "Streamlit", "梯度", "決策邊界", "作業系統", "演算法", "機器學習"):
        assert term in call["initial_prompt"], term


def test_the_audio_is_decoded_from_memory_and_handed_over_as_samples():
    model = FakeModel()
    stt.transcribe(wav_bytes(2.0), model)
    assert model.calls[0]["samples"] == pytest.approx(2.0 * 16000, abs=2)  # 傳的是 16 kHz 的取樣，不是檔名


def test_segments_are_fully_consumed():
    model = FakeModel(texts=["一", "二", "三", "四"])
    assert stt.transcribe(wav_bytes(2.0), model).text == "一二三四"


# ---------- 簡體轉台灣繁體 ----------


def test_simplified_output_becomes_taiwan_traditional():
    model = FakeModel(texts=["我们用软件实现内存管理，", "算法的复杂度是线性的"])
    text = stt.transcribe(wav_bytes(2.0), model).text
    assert text == "我們用軟件實現內存管理，算法的複雜度是線性的"  # s2tw 只轉字形，不替換詞彙
    assert not any(ch in text for ch in "们软现复杂线")  # 沒有殘留簡體字


def test_correct_traditional_algorithm_is_not_doubled():
    model = FakeModel(texts=["資料結構、演算法、作業系統", "機器學習與決策邊界"])
    assert stt.transcribe(wav_bytes(2.0), model).text == "資料結構、演算法、作業系統機器學習與決策邊界"
    assert stt.to_traditional("演算法") == "演算法"  # s2twp 會變成「演演算法」


def test_traditional_text_and_english_terms_stay_as_they_are():
    model = FakeModel(texts=["TCP 的 SYN 與 ACK，作業系統的 kernel"])
    assert stt.transcribe(wav_bytes(2.0), model).text == "TCP 的 SYN 與 ACK，作業系統的 kernel"


def test_small_ideographic_comma_becomes_the_normal_one_but_fullwidth_digits_are_left_alone():
    model = FakeModel(texts=["用 Python﹑和 Streamlit", "第１點"])
    text = stt.transcribe(wav_bytes(2.0), model).text
    assert "﹑" not in text and "Python、和 Streamlit" in text
    assert "１" in text  # 全形數字被當標點的情況先不處理，讓使用者在確認畫面修改


# ---------- 空音訊、太短、空字串：不丟例外 ----------


def test_empty_bytes_give_empty_text_and_never_touch_the_model():
    model = FakeModel()
    result = stt.transcribe(b"", model)
    assert result == stt.Transcription("", 0.0, 0.0, 0.0)
    assert model.calls == []


def test_audio_shorter_than_one_second_gives_empty_text_without_calling_the_model():
    model = FakeModel()
    result = stt.transcribe(wav_bytes(0.5), model)
    assert result.text == "" and result.audio_seconds == pytest.approx(0.5, abs=0.01)
    assert result.speech_seconds == 0.0 and model.calls == []


def test_exactly_one_second_is_still_transcribed():
    model = FakeModel()
    assert stt.transcribe(wav_bytes(1.0), model).text != ""
    assert len(model.calls) == 1


@pytest.mark.parametrize("texts", [[], [""], ["  ", "\n"]])
def test_an_empty_transcript_gives_empty_text(texts):
    result = stt.transcribe(wav_bytes(2.0), FakeModel(texts=texts, after_vad=0.0))
    assert result.text == "" and result.speech_seconds == 0.0
    assert result.audio_seconds == pytest.approx(2.0, abs=0.01)


# ---------- 模型清單與載入 ----------


def test_model_list_has_small_and_large_v3_turbo():
    assert "small" in stt.STT_MODELS and "large-v3-turbo" in stt.STT_MODELS
    assert stt.DEFAULT_MODEL in stt.STT_MODELS


def test_installed_faster_whisper_accepts_those_model_names():
    from faster_whisper import utils  # 只查名稱對照表，不下載

    for name in stt.STT_MODELS:
        assert name in utils._MODELS, name
    assert utils._MODELS["large-v3-turbo"] == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"


def test_load_model_uses_cpu_and_int8(monkeypatch):
    import faster_whisper

    seen = {}

    class Recorder:
        def __init__(self, *args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs

    monkeypatch.setattr(faster_whisper, "WhisperModel", Recorder)
    assert isinstance(stt.load_model("small"), Recorder)
    assert seen["args"] == ("small",) and seen["kwargs"] == {"device": "cpu", "compute_type": "int8"}


# ---------- 模組本身 ----------


def test_stt_does_not_import_streamlit_and_writes_no_files():
    source = (ROOT / "interview_agent" / "stt.py").read_text(encoding="utf-8")
    code = [line for line in source.splitlines() if line.startswith(("import ", "from ")) or line.startswith("    from ")]
    assert not any("streamlit" in line for line in code)  # 說明文字可以提到 streamlit，但不能 import
    for forbidden in ("open(", "write_bytes", "NamedTemporaryFile", "tempfile", ".write("):
        assert forbidden not in source, forbidden
    assert "BytesIO" in source  # 從記憶體讀音訊


def test_audio_patterns_are_gitignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in ("recordings/", "*.wav", "*.m4a", "*.mp3", "*.webm"):
        assert pattern in ignore, pattern
