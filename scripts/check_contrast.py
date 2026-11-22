"""列出色票每一組文字／背景的對比，並可重新產生 .streamlit/config.toml。

    uv run python scripts/check_contrast.py                 # 只印對比表
    uv run python scripts/check_contrast.py --write-config  # 同時依 theme.py 重寫 .streamlit/config.toml
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from interview_agent import theme  # noqa: E402


def main() -> int:
    results = theme.check_all()
    for label, fg, bg, need, ratio, ok in results:
        print(f"{'OK  ' if ok else 'FAIL'} {ratio:5.2f}:1（要求 {need}）  {label}  {fg} / {bg}")
    if "--write-config" in sys.argv:
        (ROOT / ".streamlit" / "config.toml").write_text(theme.config_toml(), encoding="utf-8")
        print("已重寫 .streamlit/config.toml")
    return 0 if all(r[-1] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
