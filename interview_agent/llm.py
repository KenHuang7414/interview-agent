"""統一的模型呼叫：要求輸出符合指定格式，並把每次呼叫記進監控紀錄。"""
from __future__ import annotations

import time
from typing import TypeVar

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
) -> T:
    model = model or config.MODEL_FAST
    start = time.time()
    resp = get_client().messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=model_cls,
    )
    result = resp.parsed_output
    if result is None:
        raise ValueError(f"{agent} 沒有產生符合格式的輸出，stop_reason={getattr(resp, 'stop_reason', None)}")
    usage = getattr(resp, "usage", None)
    tracing.log(
        agent=agent,
        model=model,
        user_input=user,
        output=result.model_dump(),
        input_tokens=getattr(usage, "input_tokens", None),
        output_tokens=getattr(usage, "output_tokens", None),
        seconds=round(time.time() - start, 2),
        **(meta or {}),
    )
    return result
