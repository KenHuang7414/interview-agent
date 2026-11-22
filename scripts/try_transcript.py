"""手動試跑成績單抽取，檢查抽取與驗證有沒有效。用法（在專案根目錄）：

    uv run python scripts/try_transcript.py <成績單.pdf>

會呼叫一次 Anthropic API（用 config.MODEL_FAST），所以會花一點點錢。
只印數字：頁數、學期數、課程數、每學期的驗證結果（通過或不一致，附兩邊的數字）、token 用量。
絕對不印課名、成績、姓名。不要把成績單放進專案資料夾 commit（.gitignore 已經擋掉 pdf 與 jpg）。
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 讓腳本能直接 import interview_agent

from interview_agent import transcript  # noqa: E402


def fmt(x: float | None) -> str:
    return "沒有" if x is None else f"{x:.2f}".rstrip("0").rstrip(".")


def verdict(ok: bool | None) -> str:
    return "沒有可比的數字" if ok is None else ("通過" if ok else "不一致")


def main() -> int:
    if len(sys.argv) != 2:
        print("用法：uv run python scripts/try_transcript.py <成績單.pdf>")
        return 2
    path = Path(sys.argv[1])
    if not path.is_file():
        print("找不到檔案")
        return 2
    data = path.read_bytes()
    try:
        from pypdf import PdfReader

        pages = len(PdfReader(io.BytesIO(data)).pages)
    except Exception:
        pages = None

    usage = {"calls": 0, "input": 0, "output": 0}

    def on_usage(u: dict) -> None:
        usage["calls"] += 1
        usage["input"] += u["input_tokens"]
        usage["output"] += u["output_tokens"]

    try:
        t = transcript.extract(pdf=data, on_usage=on_usage)
    except transcript.TranscriptError as e:
        print(f"抽取失敗：{e}")
        return 1

    checks, issues = transcript.check_transcript(t)
    print(f"PDF 頁數：{pages if pages is not None else '讀不出來'}")
    print(f"學期數：{len(t.terms)}　課程數：{sum(len(x.courses) for x in t.terms)}")
    for i, (term, c) in enumerate(zip(t.terms, checks), start=1):
        print(
            f"學期 {i}：課程 {len(term.courses)} 門 | "
            f"學分加總 算出 {fmt(c.credits_computed)} / 印出 {fmt(c.credits_printed)} → {verdict(c.credits_ok)} | "
            f"學期平均 算出 {fmt(c.average_computed)} / 印出 {fmt(c.average_printed)} → {verdict(c.average_ok)}"
        )
    print(f"範圍檢查等其他警告：{sum(1 for x in issues if x.kind == 'range')} 則")
    excluded = sum(1 for r in transcript.rows(t) if r.excluded_by_category)
    print(f"類別標記屬於預設排除（{'、'.join(sorted(transcript.EXCLUDED_CATEGORIES))}）的課程：{excluded} 門")
    print(f"token：呼叫 {usage['calls']} 次，輸入 {usage['input']}，輸出 {usage['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
