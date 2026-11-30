"""手動試語音轉文字：uv run python scripts/try_stt.py <音檔> [--model small|large-v3-turbo]

音檔可以是 wav、m4a（Windows 錄音機）、mp3、webm 等 PyAV 讀得了的格式。
全部在本機處理，音訊不送到任何 API。第一次執行會先下載模型。
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# 在 Windows 沒開開發人員模式時，Hugging Face 會對「無法建立符號連結」警告一大串；快取照樣能用，這裡關掉警告
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from interview_agent import stt  # noqa: E402

# 這個腳本要印中文：Windows 主控台預設不是 UTF-8
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def cache_dir() -> str:
    from huggingface_hub import constants

    return str(constants.HF_HUB_CACHE)


def main() -> int:
    parser = argparse.ArgumentParser(description="本機語音轉文字（faster-whisper）")
    parser.add_argument("audio", help="音檔路徑（wav、m4a、mp3、webm…）")
    parser.add_argument("--model", default=stt.DEFAULT_MODEL, choices=stt.STT_MODELS)
    args = parser.parse_args()

    path = Path(args.audio)
    if not path.is_file():
        print(f"找不到音檔：{path}", file=sys.stderr)
        return 1

    print(f"模型：{args.model}")
    print(f"模型快取位置：{cache_dir()}")
    print("第一次使用這個模型會從 Hugging Face 下載（small 約 0.5 GB，large-v3-turbo 約 1.6 GB），請稍等；"
          "之後就直接用本機快取。")

    t0 = time.perf_counter()
    model = stt.load_model(args.model)
    load_seconds = time.perf_counter() - t0

    result = stt.transcribe(path.read_bytes(), model)  # 從記憶體讀，不寫入任何暫存檔

    ratio = result.elapsed_seconds / result.audio_seconds if result.audio_seconds else 0.0
    print()
    print(f"模型載入秒數：{load_seconds:.1f}")
    print(f"audio_seconds：{result.audio_seconds:.1f}")
    print(f"speech_seconds：{result.speech_seconds:.1f}")
    print(f"elapsed_seconds：{result.elapsed_seconds:.1f}")
    print(f"即時倍率（elapsed / audio）：{ratio:.2f}")
    print("轉出的文字：")
    print(result.text if result.text else "（空：音訊太短、沒有偵測到說話，或轉出空字串）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
