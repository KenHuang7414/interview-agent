"""語音作答的狀態轉換（不依賴 streamlit）：用假的 transcribe 結果測。不載入模型、不呼叫 API。"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from interview_agent import config, stt, voice
from test_stt import wav_bytes

ROOT = Path(__file__).resolve().parent.parent
AUDIO = wav_bytes(2.0)


def fake_result(text="TCP 三向交握的流程", audio=12.5, speech=10.0, elapsed=7.5):
    return stt.Transcription(text, audio, speech, elapsed)


def fake_transcribe(result):
    seen = []

    def transcribe(audio_bytes, model):
        seen.append((audio_bytes, model))
        return result

    transcribe.seen = seen
    return transcribe


def to_confirming(text="TCP 三向交握的流程", **kw):
    state = voice.new_state(turn_key=3)
    assert voice.begin_transcription(state, AUDIO)
    voice.finish_transcription(state, fake_transcribe(fake_result(text, **kw)), "MODEL", "large-v3-turbo")
    return state


# ---------- 錄音 → 確認 → 送出 ----------


def test_record_then_confirm_then_submit():
    state = voice.new_state(turn_key=3)
    assert state.phase == voice.WAITING and state.available
    assert voice.begin_transcription(state, AUDIO)
    assert state.phase == voice.TRANSCRIBING and state.audio == AUDIO

    transcribe = fake_transcribe(fake_result())
    voice.finish_transcription(state, transcribe, "MODEL", "large-v3-turbo")
    assert transcribe.seen == [(AUDIO, "MODEL")]
    assert state.phase == voice.CONFIRMING and state.text == "TCP 三向交握的流程"
    assert state.audio is None  # 轉完音訊就丟掉
    assert (state.audio_seconds, state.speech_seconds, state.stt_seconds) == (12.5, 10.0, 7.5)

    before = state.recordings
    submission = voice.confirm(state, "TCP 三向交握的流程是這樣")
    assert submission.text == "TCP 三向交握的流程是這樣"  # 送出的是使用者確認（修改過）的文字
    assert submission.trace["input_mode"] == "voice" and submission.trace["edited_chars"] == 3  # 多了「是這樣」
    assert state.phase == voice.WAITING and state.text == "" and state.recordings == before + 1


def test_confirm_without_editing_records_zero_edits():
    state = to_confirming()
    assert voice.confirm(state, state.text).trace["edited_chars"] == 0


def test_blank_confirmation_is_handed_over_as_is_for_the_normal_skip_rule():
    state = to_confirming()
    submission = voice.confirm(state, "")  # 空白或「不知道」由原本的送出流程判斷成跳過
    assert submission.text == "" and submission.trace["submitted_chars"] == 0


def test_confirm_is_ignored_when_not_confirming():
    assert voice.confirm(voice.new_state(), "x") is None
    state = to_confirming()
    voice.confirm(state, "x")
    assert voice.confirm(state, "x") is None  # 連按兩次，第二次不會再送一次


# ---------- 重錄 ----------


def test_redo_throws_the_text_away_and_changes_the_recorder_key():
    state = to_confirming()
    key_before = state.widget_key
    voice.redo(state)
    assert state.phase == voice.WAITING and state.text == "" and state.widget_key != key_before


def test_the_recorder_key_is_turn_plus_recording_count():
    state = voice.new_state(turn_key=4)
    assert state.widget_key == "voice_audio_4_0"
    voice.sync_turn(state, 5)
    assert state.widget_key == "voice_audio_5_0"  # 換題：新的 key，錄音清空


# ---------- 空字串 ----------


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_empty_transcript_goes_back_to_waiting_with_a_notice(text):
    state = voice.new_state(turn_key=1)
    voice.begin_transcription(state, AUDIO)
    key_before = state.widget_key
    voice.finish_transcription(state, fake_transcribe(fake_result(text, speech=0.0)), "MODEL", "small")
    assert state.phase == voice.WAITING and state.notice == "沒有聽到內容，請重錄或改用打字"
    assert state.available  # 空字串不是故障，可以再錄
    assert state.widget_key != key_before and state.audio is None


# ---------- 失敗：退回打字 ----------


def test_transcribe_exception_falls_back_to_typing_only_without_leaking_anything():
    def boom(audio_bytes, model):
        raise RuntimeError("secret words the user said")

    state = voice.new_state(turn_key=1)
    voice.begin_transcription(state, AUDIO)
    voice.finish_transcription(state, boom, "MODEL", "small")  # 不丟例外
    assert not state.available and state.phase == voice.WAITING and state.audio is None
    assert "RuntimeError" in state.unavailable_reason and "只能打字" in state.unavailable_reason
    assert "secret" not in state.unavailable_reason  # 只放例外類型，不放訊息
    assert not voice.begin_transcription(state, AUDIO)  # 之後不再接受錄音


def test_mark_unavailable_drops_the_audio():
    state = voice.new_state()
    voice.begin_transcription(state, AUDIO)
    voice.mark_unavailable(state, voice.NOT_INSTALLED_NOTICE)
    assert state.audio is None and not state.available and "只能打字" in state.unavailable_reason


def test_begin_transcription_needs_audio_and_the_waiting_phase():
    state = voice.new_state()
    assert not voice.begin_transcription(state, None) and not voice.begin_transcription(state, b"")
    assert voice.begin_transcription(state, AUDIO)
    assert not voice.begin_transcription(state, AUDIO)  # 已經在轉了


# ---------- 換題 ----------


def test_a_new_turn_drops_unfinished_work_but_keeps_availability_and_the_last_stats():
    state = to_confirming()
    voice.sync_turn(state, 4)
    assert state.phase == voice.WAITING and state.text == "" and state.turn_key == 4
    assert state.last == {"audio_seconds": 12.5, "stt_seconds": 7.5, "model": "large-v3-turbo"}
    broken = voice.mark_unavailable(voice.new_state(turn_key=1), "x")
    assert not voice.sync_turn(broken, 2).available


def test_the_same_turn_keeps_the_state():
    state = to_confirming()
    voice.sync_turn(state, 3)
    assert state.phase == voice.CONFIRMING and state.text


# ---------- 等待時間預估 ----------


def test_estimate_uses_the_ratio_in_config():
    assert config.STT_REALTIME_RATIO == {"large-v3-turbo": 0.6, "small": 0.3}
    assert voice.estimate_seconds(20.0, "large-v3-turbo") == 12
    assert voice.estimate_seconds(20.0, "small") == 6
    assert voice.estimate_seconds(0.2, "small") == 1  # 至少 1 秒
    assert voice.estimate_seconds(10.0, "unknown") == 6  # 不認得的模型用比較慢的倍率


def test_the_ratio_constants_are_documented_as_measured_with_synthetic_speech():
    source = (ROOT / "interview_agent" / "config.py").read_text(encoding="utf-8")
    assert "合成語音" in source.split("STT_REALTIME_RATIO")[0].split("STT_DEFAULT_MODEL")[1]


def test_wav_seconds_reads_the_header_and_never_raises():
    assert voice.wav_seconds(wav_bytes(1.5)) == pytest.approx(1.5, abs=0.01)
    assert voice.wav_seconds(b"not a wav") == 0.0 and voice.wav_seconds(b"") == 0.0


# ---------- 修改字數（difflib） ----------


@pytest.mark.parametrize("a,b,expected", [
    ("", "", 0),
    ("abc", "abc", 0),
    ("三項交握", "三向交握", 1),  # 取代 1 字
    ("交握", "三向交握", 2),  # 新增 2 字
    ("三向交握", "交握", 2),  # 刪掉 2 字
    ("今天天氣很好", "完全不同的句子", 7),
])
def test_edit_chars(a, b, expected):
    assert voice.edit_chars(a, b) == expected


# ---------- 紀錄欄位：只有數字與代碼，沒有文字 ----------


def test_voice_trace_has_exactly_the_agreed_fields_and_no_text():
    state = to_confirming("我們用 SYN 與 ACK 建立連線")
    trace = voice.confirm(state, "我們用 SYN 加 ACK 建立連線，而且序號不同").trace
    assert tuple(trace) == voice.VOICE_TRACE_KEYS
    assert trace["input_mode"] == "voice" and trace["stt_model"] == "large-v3-turbo"
    assert (trace["audio_seconds"], trace["speech_seconds"], trace["stt_seconds"]) == (12.5, 10.0, 7.5)
    assert trace["transcribed_chars"] == len("我們用 SYN 與 ACK 建立連線")
    assert trace["submitted_chars"] == len("我們用 SYN 加 ACK 建立連線，而且序號不同")
    dumped = json.dumps(trace, ensure_ascii=False)
    assert "SYN" not in dumped and "連線" not in dumped
    for k, v in trace.items():
        assert isinstance(v, (int, float)) or k in ("input_mode", "stt_model")  # 其餘全是數字


def test_typed_trace_only_has_the_input_mode():
    assert voice.typed_trace() == {"input_mode": "typed"}


# ---------- 程式決策紀錄的那一行 ----------


def test_describe_last_shows_lengths_and_model_only():
    state = to_confirming("很長的一段內容" * 5)
    line = voice.describe_last(state.last)
    assert line == "語音轉文字：錄音 12.5 秒，轉換 7.5 秒，模型 large-v3-turbo"
    assert "內容" not in line
    assert voice.describe_last(None) is None


# ---------- 模組本身 ----------


def test_voice_module_does_not_import_streamlit_or_faster_whisper_or_write_files():
    source = (ROOT / "interview_agent" / "voice.py").read_text(encoding="utf-8")
    code = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not any("streamlit" in line or "faster_whisper" in line for line in code)
    for forbidden in ("write_bytes", "tempfile", "NamedTemporaryFile", "write_text"):
        assert forbidden not in source, forbidden
    assert "wave.open(io.BytesIO(" in source and not re.search(r"(?<![\w.])open\(", source)  # 只從記憶體讀，沒有開檔案
