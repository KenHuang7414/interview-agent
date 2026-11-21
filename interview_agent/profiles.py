"""面試風格設定檔：風格是資料（profiles/*.json），不是程式。載入時用 Pydantic 驗證。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import config

# 每種 kind 決定「錨點」的來源，見 planner.choose_anchor。
Kind = Literal["portfolio", "research_plan", "advisor_fit", "domain", "problem_solving", "general"]
KINDS: tuple[str, ...] = (
    "portfolio",
    "research_plan",
    "advisor_fit",
    "domain",
    "problem_solving",
    "general",
)
KIND_LABELS = {
    "portfolio": "備審資料",
    "research_plan": "研究計畫",
    "advisor_fit": "指導教授契合度",
    "domain": "專業知識",
    "problem_solving": "解題方式",
    "general": "一般題",
    "intro": "自我介紹",  # 固定開場，不是規劃器抽的題型，所以不在 KINDS 裡
}

# 設定檔沒有填 pool 時的後備內容。這些是通用情境，不涉及任何學校的資訊。
DEFAULT_PROBLEM_SEEDS = [
    "一個你負責的系統上線後突然變得很慢，你會怎麼找出原因？",
    "團隊裡有人進度嚴重落後，而交付期限只剩一週，你會怎麼處理？",
    "你拿到一份很雜亂的資料，要在兩天內做出初步分析，你會從哪裡開始？",
    "你的實驗結果和預期完全相反，你會怎麼判斷是方法錯了還是假設錯了？",
]
DEFAULT_GENERAL_PROMPTS = [
    "請簡單介紹你自己，以及為什麼想讀研究所。",
    "你覺得自己最大的優點和最需要改進的地方各是什麼？",
    "如果沒有錄取，你接下來的規劃是什麼？",
    "你五年後希望自己在做什麼？",
]
# 檢索類別在設定檔沒有寫 hint 時使用的檢索關鍵字。
DEFAULT_QUERIES = {
    "portfolio": "專題 作品 實作經驗 負責的部分",
    "research_plan": "研究計畫 未來研究方向 研究動機",
}


class Source(BaseModel):
    title: str
    url: str = ""
    note: str = ""


class Persona(BaseModel):
    name: str
    tone: str
    followup_depth: int = Field(default=0, ge=0, le=1)  # 0 不追問，1 最多追問一次


class BlueprintItem(BaseModel):
    kind: Kind
    label: str
    weight: int = Field(gt=0, strict=True)  # 必須是正整數
    hint: str = ""  # 檢索類別的檢索關鍵字，或其他類別給出題者的方向提示


class Pools(BaseModel):
    domain_topics: list[str] = Field(default_factory=list)
    problem_seeds: list[str] = Field(default_factory=list)
    general_prompts: list[str] = Field(default_factory=list)


class Profile(BaseModel):
    id: str
    name: str
    disclaimer: str
    sources: list[Source] = Field(default_factory=list)
    persona: Persona
    blueprint: list[BlueprintItem] = Field(min_length=1)
    pools: Pools = Field(default_factory=Pools)


def load_profile(path: Path) -> Profile:
    return Profile.model_validate_json(path.read_text(encoding="utf-8"))


def load_profiles(profile_dir: Path | None = None) -> dict[str, Profile]:
    """依檔名排序載入資料夾裡所有設定檔，回傳 {id: Profile}。"""
    profile_dir = profile_dir or config.PROFILE_DIR
    profiles: dict[str, Profile] = {}
    for path in sorted(profile_dir.glob("*.json")):
        profile = load_profile(path)
        if profile.id in profiles:
            raise ValueError(f"設定檔 id 重複：{profile.id}（{path.name}）")
        profiles[profile.id] = profile
    return profiles
