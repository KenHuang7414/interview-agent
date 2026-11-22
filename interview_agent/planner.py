"""配額與洗牌規劃器：每一題的類別與錨點由程式決定，LLM 只負責把題目寫出來。

沒有任何一個函式在這裡呼叫模型，所以同樣的輸入與 seed 一定得到同樣的結果。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from . import profiles

RETRIEVAL_KINDS = ("portfolio", "research_plan")
POOL_KINDS = ("domain", "problem_solving", "general")


def _rank(kind: str) -> int:
    """類別在 KINDS 裡的固定順位。平手時用它決勝，結果才不會受 blueprint 排列順序影響。"""
    return profiles.KINDS.index(kind)


def allocate_counts(blueprint, n_questions: int, fixed_counts: dict[str, int] | None = None) -> dict[str, int]:
    """分配各類題數。fixed_counts 指定的類別題數固定（不看比重），其餘題數依比重分配。

    固定題數合計超過 n_questions 時，依 KINDS 的順序先佔位、占滿為止。其餘類別（blueprint 裡沒被固定的）
    用最大餘數法分剩下的題數；如果沒有其他類別可分，總題數就只有固定的那些（比 n_questions 少）。
    """
    fixed = {k: max(0, int(v)) for k, v in (fixed_counts or {}).items() if v is not None}
    if not fixed:
        return _allocate_by_weight(blueprint, n_questions)
    taken: dict[str, int] = {}
    left = n_questions
    for kind in profiles.KINDS:  # 固定的順序，結果才不會受字典排列影響
        if kind in fixed:
            take = min(fixed[kind], left)
            if take > 0:
                taken[kind] = take
                left -= take
    rest = _allocate_by_weight([item for item in blueprint if item.kind not in fixed], left)
    return {**taken, **rest}


def _allocate_by_weight(blueprint, n_questions: int) -> dict[str, int]:
    """最大餘數法：先給每類取整數部分，剩下的名額依小數部分由大到小補，同分時比重高者優先，
    再同分就依 KINDS 的固定順序。

    題數少於類別數時，先只保留比重最高的 n 類，其餘類別拿 0 題。
    """
    items = [(i, item.kind, item.weight) for i, item in enumerate(blueprint)]
    if not items or n_questions <= 0:
        return {}
    if n_questions < len(items):
        items = sorted(items, key=lambda t: (-t[2], _rank(t[1]), t[0]))[:n_questions]
        items.sort(key=lambda t: t[0])
    total = sum(w for _, _, w in items)
    raw = {i: n_questions * w / total for i, _, w in items}
    counts = {i: int(raw[i]) for i, _, _ in items}
    leftover = n_questions - sum(counts.values())
    by_remainder = sorted(
        items, key=lambda t: (-(raw[t[0]] - counts[t[0]]), -t[2], _rank(t[1]), t[0])
    )
    for i, _, _ in by_remainder[:leftover]:
        counts[i] += 1

    result: dict[str, int] = {}
    for i, kind, _ in items:
        result[kind] = result.get(kind, 0) + counts[i]
    return {k: v for k, v in result.items() if v > 0}


def plan_session(blueprint, n_questions: int, seed: int, fixed_counts: dict[str, int] | None = None) -> list[str]:
    """回傳每一題的 kind。各類題數剛好等於配額，順序用 seed 洗牌，並盡量避免同類連續出現。

    fixed_counts 見 allocate_counts；固定題數只影響配額，順序一樣由 seed 決定，所以種子仍可重現。
    """
    remaining = allocate_counts(blueprint, n_questions, fixed_counts)
    rng = random.Random(seed)
    order: list[str] = []
    prev: str | None = None
    while remaining:
        slots = sum(remaining.values())
        # 依 KINDS 的固定順序走，結果只取決於權重、題數與 seed，不受 blueprint 項目的排列影響
        candidates = [k for k in profiles.KINDS if k in remaining and k != prev]
        # 某類剩下的題數已經多到「必須從現在開始隔著放」才放得完，就一定要選它
        urgent = [k for k in candidates if 2 * remaining[k] - 1 >= slots]
        if urgent:
            candidates = urgent
        if not candidates:  # 只剩同一類，避免不了就接受連續
            candidates = [k for k in profiles.KINDS if k in remaining]
        kind = rng.choices(candidates, weights=[remaining[k] for k in candidates])[0]
        order.append(kind)
        remaining[kind] -= 1
        if remaining[kind] == 0:
            del remaining[kind]
        prev = kind
    return order


# ---------- 錨點 ----------


@dataclass
class Anchor:
    kind: str  # 實際使用的類別（後備時會和 planned_kind 不同）
    planned_kind: str  # 規劃器原本排的類別
    text: str  # 給出題者看的錨點描述（主題、教授文字、檢索關鍵字）
    hits: list = field(default_factory=list)  # 檢索類別：[(Chunk, 分數)]，第一個是主要錨點
    note: str = ""  # 後備或循環的說明，顯示在活動面板
    private: bool = False  # 錨點文字是使用者的私人資料（例如成績單的課名與成績）：只能顯示，不能寫進紀錄

    def fell_back_from(self, planned_kind: str, note: str) -> "Anchor":
        """標記這個錨點是因為 planned_kind 的來源不足才改用的。"""
        self.planned_kind, self.note = planned_kind, note
        return self

    @property
    def chunk_ids(self) -> list[str]:
        return [chunk.id for chunk, _ in self.hits]

    @property
    def primary_chunk_id(self) -> str | None:
        return self.hits[0][0].id if self.hits else None


def _clean(items) -> list[str]:
    seen, out = set(), []
    for item in items:
        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def pick_pool_anchor(pool, used: list[str], seed: int, kind: str) -> tuple[str, bool]:
    """用 seed 決定 pool 的順序，依序取尚未用過的項目；全部用過就從頭循環。

    回傳 (項目, 是否已經循環)。pool 是空的會報錯，呼叫端要先處理。
    """
    items = _clean(pool)
    if not items:
        raise ValueError(f"{kind} 的 pool 是空的")
    order = items[:]
    random.Random(f"{seed}:{kind}").shuffle(order)
    unused = [x for x in order if x not in used]
    if unused:
        return unused[0], False
    return order[len(used) % len(order)], True


def pick_retrieval_hits(ranked, used_ids, k: int = 3) -> tuple[list, bool]:
    """從依分數排好的檢索結果裡排除用過的段落，取前 k 個。全部都用過就不排除（循環）。"""
    fresh = [(c, s) for c, s in ranked if c.id not in used_ids]
    if fresh:
        return fresh[:k], False
    return list(ranked[:k]), True


@dataclass
class AnchorState:
    """記錄這一場已經用過哪些錨點。"""

    used_pool: dict[str, list[str]] = field(default_factory=dict)
    used_chunk_ids: set[str] = field(default_factory=set)


def _general_fallback(kind: str, note: str, state: AnchorState, seed: int, pools) -> Anchor:
    return choose_anchor("general", state=state, seed=seed, pools=pools).fell_back_from(kind, note)


def choose_anchor(
    kind: str,
    *,
    state: AnchorState,
    seed: int,
    hint: str = "",
    pools: profiles.Pools | None = None,
    advisor_text: str = "",
    search_fn: Callable[[str], list] | None = None,
    domain_private: bool = False,
) -> Anchor:
    """依類別決定錨點，並把用過的錨點記進 state。

    search_fn(query) 回傳依分數排好的 [(Chunk, 分數)]；沒有上傳資料時傳 None。
    錨點來源不足時改成其他類別，原因寫在 Anchor.note。
    """
    pools = pools or profiles.Pools()

    if kind in RETRIEVAL_KINDS:
        if search_fn is None:
            return _general_fallback(kind, "沒有上傳備審資料，改成一般題", state, seed, pools)
        query = hint.strip() or profiles.DEFAULT_QUERIES[kind]
        hits, recycled = pick_retrieval_hits(search_fn(query), state.used_chunk_ids)
        if not hits:
            return _general_fallback(kind, "檢索不到任何段落，改成一般題", state, seed, pools)
        state.used_chunk_ids.add(hits[0][0].id)
        note = "所有段落都用過了，從頭循環" if recycled else ""
        return Anchor(kind, kind, query, hits, note)

    if kind == "advisor_fit":
        text = advisor_text.strip()
        if not text:
            return _general_fallback(kind, "沒有填想找的教授或研究室，改成一般題", state, seed, pools)
        return Anchor(kind, kind, text)

    if kind == "domain":
        pool = pools.domain_topics
        if not _clean(pool):
            return _general_fallback(kind, "沒有專業科目清單，改成一般題", state, seed, pools)
    elif kind == "problem_solving":
        pool = pools.problem_seeds or profiles.DEFAULT_PROBLEM_SEEDS
    elif kind == "general":
        pool = pools.general_prompts or profiles.DEFAULT_GENERAL_PROMPTS
    else:
        raise ValueError(f"不認得的類別：{kind}")

    used = state.used_pool.setdefault(kind, [])
    text, recycled = pick_pool_anchor(pool, used, seed, kind)
    used.append(text)
    private = domain_private and kind == "domain"
    return Anchor(kind, kind, text, note="項目都用過了，從頭循環" if recycled else "", private=private)
