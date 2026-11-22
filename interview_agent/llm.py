"""統一的模型呼叫：要求輸出符合指定格式，並把每次呼叫記進監控紀錄。"""
from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

from . import config, tracing

load_dotenv()
T = TypeVar("T", bound=BaseModel)
_client = None


def get_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()  # 自動讀取環境變數 ANTHROPIC_API_KEY
    return _client


def ask(
    agent: str,
    model_cls: type[T],
    system: str,
    user: str,
    model: str | None = None,
    max_tokens: int = 1500,
    meta: dict | None = None,
    log_text: bool = True,
    trace_file: Path | None = None,
    on_usage: Callable[[dict], None] | None = None,
    pdf: bytes | None = None,
) -> T:
    """log_text=False 時，紀錄只存輸入與輸出的字數，不存備審資料或回答的內容。

    on_usage 會收到這次呼叫的 token 用量，App 用它更新活動面板。
    pdf 有給的話，會用 document block（base64）把整份 PDF 連同 user 文字一起送出；
    紀錄只多記 PDF 的位元組數。
    """
    model = model or config.MODEL_FAST
    start = time.time()
    if pdf is None:
        content = user
    else:
        content = [
            {
                "type": "document",
                "source": {"type": "base64", "media_type": "application/pdf", "data": base64.b64encode(pdf).decode("ascii")},
            },
            {"type": "text", "text": user},
        ]
    resp = get_client().messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=model_cls,
    )
    result = resp.parsed_output
    if result is None:
        raise ValueError(f"{agent} 沒有產生符合格式的輸出，stop_reason={getattr(resp, 'stop_reason', None)}")
    usage = getattr(resp, "usage", None)
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    seconds = round(time.time() - start, 2)
    if log_text:
        content = {"user_input": user, "output": result.model_dump()}
    else:
        content = {
            "user_chars": len(user),
            "output_chars": len(result.model_dump_json()),
            **({"pdf_bytes": len(pdf)} if pdf is not None else {}),
        }
    tracing.log(
        trace_file=trace_file,
        agent=agent,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        seconds=seconds,
        **content,
        **(meta or {}),
    )
    if on_usage is not None:
        on_usage(
            {
                "agent": agent,
                "model": model,
                "input_tokens": input_tokens or 0,
                "output_tokens": output_tokens or 0,
                "seconds": seconds,
            }
        )
    return result
