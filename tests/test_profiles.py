"""設定檔驗證測試，不呼叫 API。"""
import copy
import json

import pytest
from pydantic import ValidationError

from interview_agent import profiles

DISCLAIMER = "各類題目的比重是暫定預設值，可在畫面上調整。風格描述由使用者整理，來源待補，非官方資料。"

VALID = {
    "id": "t",
    "name": "測試",
    "disclaimer": "x",
    "sources": [],
    "persona": {"name": "教授", "tone": "自然", "followup_depth": 1},
    "blueprint": [
        {"kind": "portfolio", "label": "備審資料", "weight": 3, "hint": ""},
        {"kind": "general", "label": "一般題", "weight": 1},
    ],
    "pools": {"domain_topics": ["資料結構"], "problem_seeds": [], "general_prompts": []},
}


def variant(**changes):
    data = copy.deepcopy(VALID)
    data.update(changes)
    return data


def test_valid_profile_passes():
    p = profiles.Profile.model_validate(VALID)
    assert [b.weight for b in p.blueprint] == [3, 1]


@pytest.mark.parametrize("weight", [0, -1, -10])
def test_non_positive_weight_is_rejected(weight):
    blueprint = [{"kind": "portfolio", "label": "x", "weight": weight}]
    with pytest.raises(ValidationError):
        profiles.Profile.model_validate(variant(blueprint=blueprint))


@pytest.mark.parametrize("weight", [2.5, "3"])
def test_non_integer_weight_is_rejected(weight):
    blueprint = [{"kind": "portfolio", "label": "x", "weight": weight}]
    with pytest.raises(ValidationError):
        profiles.Profile.model_validate(variant(blueprint=blueprint))


def test_unknown_kind_is_rejected():
    blueprint = [{"kind": "trivia", "label": "x", "weight": 1}]
    with pytest.raises(ValidationError):
        profiles.Profile.model_validate(variant(blueprint=blueprint))


def test_empty_blueprint_is_rejected():
    with pytest.raises(ValidationError):
        profiles.Profile.model_validate(variant(blueprint=[]))


def test_followup_depth_must_be_zero_or_one():
    persona = {"name": "教授", "tone": "自然", "followup_depth": 2}
    with pytest.raises(ValidationError):
        profiles.Profile.model_validate(variant(persona=persona))


def test_all_four_profiles_load():
    loaded = profiles.load_profiles()
    assert set(loaded) == {"ncu_demo", "ntust_demo", "generic_balanced", "custom"}
    for p in loaded.values():
        assert p.disclaimer == DISCLAIMER
        assert p.sources == []  # 來源待補，不可以自己編
        assert p.blueprint


def test_profile_weights_match_the_brief():
    loaded = profiles.load_profiles()
    weights = {pid: {b.kind: b.weight for b in p.blueprint} for pid, p in loaded.items()}
    assert weights["ncu_demo"] == {"portfolio": 40, "research_plan": 30, "advisor_fit": 20, "general": 10}
    assert weights["ntust_demo"] == {"domain": 50, "portfolio": 25, "problem_solving": 15, "general": 10}
    assert weights["generic_balanced"] == {"portfolio": 30, "domain": 30, "problem_solving": 30, "general": 10}
    assert loaded["ntust_demo"].pools.domain_topics == ["資料結構", "演算法", "作業系統", "計算機組織", "機器學習"]


def test_load_profile_from_file(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(VALID, ensure_ascii=False), encoding="utf-8")
    assert profiles.load_profile(path).name == "測試"
