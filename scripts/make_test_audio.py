"""產生測試用的合成語音（開發工具）：uv run python scripts/make_test_audio.py

用 edge-tts 讀三段固定的口試稿，女聲與男聲各一份，共 6 個 mp3，存到 recordings/（已在 .gitignore）。
注意：edge-tts 會把稿子送到微軟的線上語音服務，所以只能放這裡寫死的公開測試稿，不要改成讀個人資料。
連不上線時直接失敗，不改用別的方法。
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "recordings"

VOICES = {"female": "zh-TW-HsiaoChenNeural", "male": "zh-TW-YunJheNeural"}

SCRIPTS = {
    "intro": (
        "各位教授好，我是中央大學資訊工程學系的學生。大學期間我修了資料結構、演算法、作業系統與計算機網路，"
        "也修了機器學習與資訊安全相關的課。這學期我做了一個面試練習 Agent，用 Python 和 Streamlit 搭介面，"
        "串接大型語言模型出題和評分。"
    ),
    "tcp": (
        "TCP 三向交握的流程是：客戶端先送 SYN，帶自己的初始序號；伺服器回 SYN 加 ACK，"
        "確認收到並帶自己的 sequence number；客戶端再送 ACK。如果只用兩個訊息，"
        "延遲的舊 SYN 可能讓伺服器建立半開連線，也就是 SYN flood 攻擊利用的地方。"
    ),
    "adv": (
        "對抗式樣本是在輸入加上人眼看不出來的微小擾動，讓模型判斷錯誤。"
        "像 FGSM 就是沿著梯度方向找出讓損失上升最快的擾動，把樣本推過決策邊界。"
        "CNN 的 kernel 學到的紋理特徵，也可能被攻擊者利用。"
    ),
}

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


async def main() -> int:
    import edge_tts

    # --only female|male：只產生一種聲音（男聲 zh-TW-YunJheNeural 在某些時候服務端不回音訊）
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    voices = {g: v for g, v in VOICES.items() if only in (None, g)}
    OUT_DIR.mkdir(exist_ok=True)
    available = {v["ShortName"] for v in await edge_tts.list_voices()}
    for voice in voices.values():
        if voice not in available:
            print(f"找不到聲音：{voice}", file=sys.stderr)
            return 1
    for name, text in SCRIPTS.items():
        for gender, voice in voices.items():
            path = OUT_DIR / f"{name}_{gender}.mp3"
            await edge_tts.Communicate(text, voice).save(str(path))
            print(f"{path.relative_to(ROOT)}  {voice}  {path.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except Exception as e:  # 連不上微軟的服務等：照實回報，不改用別的方法
        print(f"edge-tts 失敗：{type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(2)
