"""A4：作答時間預估的測試。不呼叫 API。"""
import pytest

from interview_agent import timing
from interview_agent.timing import count_units, describe, estimate_seconds


def test_defaults_are_the_documented_estimates():
    assert timing.DEFAULT_RATE == 4.5 and timing.DEFAULT_LIMIT_SECONDS == 120
    assert "校準" in timing.CALIBRATION_NOTE and "估計" in timing.CALIBRATION_NOTE


@pytest.mark.parametrize("text,units", [
    ("你好嗎", 3),
    ("Hello world", 4),  # 兩個英文單字，各 2 單位
    ("你好, world!", 4),  # 標點不計：2 + 2
    ("我用 Python 寫 API", 7),  # 我、用、寫 = 3；Python、API = 4
    ("，。！？、；：「」（）…", 0),  # 全是標點
    ("  \n\t  ", 0),  # 空白不計
    ("", 0),
    ("GPT-4 和 don't", 2 * 1 + 1 + 2 * 1),  # 連字號與撇號在單字裡：GPT-4 算 1 個單字、don't 算 1 個，和 = 1 個中文字
    ("機器學習 machine learning", 4 + 4),
    ("113 學年度", 2 + 3),  # 數字連續一串算一個單字
])
def test_count_units(text, units):
    assert count_units(text) == units


def test_punctuation_and_whitespace_do_not_change_the_count():
    assert count_units("我喜歡寫程式") == count_units("我，喜歡。寫 程式！\n")


def test_seconds_are_units_divided_by_the_rate():
    text = "字" * 90
    assert estimate_seconds(text, 4.5) == pytest.approx(20.0)
    assert estimate_seconds(text, 3.0) == pytest.approx(30.0)
    assert estimate_seconds("", 4.5) == 0


def test_rate_must_be_positive():
    with pytest.raises(ValueError):
        estimate_seconds("字", 0)


def test_message_over_limit():
    est = describe("字" * 600, rate=4.5, limit=120)  # 600 / 4.5 = 133.3 → 133 秒
    assert est.status == "over" and est.seconds == 133
    assert est.message == "預估約 133 秒，超過時限 120 秒 13 秒（這只是估計）。"


def test_message_under_limit():
    est = describe("字" * 405, rate=4.5, limit=120)  # 90 秒
    assert est.status == "under" and est.seconds == 90
    assert est.message == "預估約 90 秒，不足時限 120 秒 30 秒（這只是估計）。"


def test_message_exactly_at_limit():
    est = describe("字" * 540, rate=4.5, limit=120)
    assert est.status == "exact" and est.message == "預估約 120 秒，剛好是時限 120 秒（這只是估計）。"


def test_empty_text_has_its_own_message():
    est = describe("，。", rate=4.5, limit=120)
    assert est.status == "empty" and est.seconds == 0 and "估計" in est.message


def test_custom_rate_and_limit_change_the_result():
    text = "字" * 300
    assert describe(text, rate=4.5, limit=60).status == "over"  # 67 秒
    assert describe(text, rate=6.0, limit=60).status == "under"  # 50 秒
    assert describe(text, rate=5.0, limit=60).status == "exact"  # 60 秒


def test_every_message_says_it_is_only_an_estimate_and_starts_with_the_estimate():
    for text in ["字" * 10, "字" * 1000, "字" * 540]:
        message = describe(text).message
        assert message.startswith("預估約 ") and "秒" in message and "只是估計" in message
