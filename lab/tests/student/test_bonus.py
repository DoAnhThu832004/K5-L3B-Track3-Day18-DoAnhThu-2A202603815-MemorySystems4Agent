"""Bonus B1 (confidence threshold) và B2 (memory decay) — test xác định, chạy offline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import DecayPolicy, UserProfileStore, extract_profile_candidates


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _agent(tmp_path: Path, threshold: float, decay: DecayPolicy | None = None) -> AdvancedAgent:
    cfg = replace(load_config(), state_dir=tmp_path, confidence_threshold=threshold, live_mode=False)
    agent = AdvancedAgent(cfg, force_offline=True)
    if decay is not None:
        agent.profile_store.decay = decay
    return agent


# ----------------------------- B1: confidence -----------------------------


def test_confidence_scores_hedged_lower_than_certain() -> None:
    certain = extract_profile_candidates("Mình đang sống ở Hải Phòng.")
    hedged = extract_profile_candidates("Hình như tháng sau mình sẽ chuyển vào Sài Gòn.")
    weak_cue = extract_profile_candidates("Tuần này mình làm việc ở Đà Nẵng.")
    assert certain["location"] == ("Hải Phòng", 0.9)
    assert hedged["location"][0] == "Sài Gòn" and hedged["location"][1] < 0.7
    assert weak_cue["location"][1] < 0.7


def test_threshold_blocks_hedged_overwrite_before_after(tmp_path: Path) -> None:
    turns = [
        "Mình đang sống ở Hải Phòng. Nghề nghiệp của mình là kỹ sư dữ liệu.",
        "Hình như tháng sau mình sẽ chuyển vào Sài Gòn.",
        "Có lẽ mình sẽ chuyển sang làm product manager.",
    ]
    question = "Hiện tại mình đang ở đâu và làm nghề gì?"

    before = _agent(tmp_path / "t0", threshold=0.0)
    after = _agent(tmp_path / "t07", threshold=0.7)
    for turn in turns:
        before.reply("u", "learn", turn)
        after.reply("u", "learn", turn)

    ans_before = _norm(before.reply("u", "ask", question)["response"])
    ans_after = _norm(after.reply("u", "ask", question)["response"])
    assert "sài gòn" in ans_before and "product manager" in ans_before
    assert "hải phòng" in ans_after and "kỹ sư dữ liệu" in ans_after
    assert "sài gòn" not in ans_after and "product manager" not in ans_after

    assert after.profile_store.read_meta("u")["facts"]["location"]["c"] == 0.9


def test_threshold_too_high_drops_true_facts(tmp_path: Path) -> None:
    agent = _agent(tmp_path, threshold=0.95)
    agent.reply("u", "learn", "Mình tên là Khánh Linh. Nghề nghiệp của mình là kỹ sư dữ liệu.")
    facts = agent.profile_store.read_facts("u")
    assert facts.get("name") == "Khánh Linh"
    assert "profession" not in facts




FAST = DecayPolicy(half_life_turns=(("name", 0),), default_half_life=10, min_strength=0.25, max_mentions=3)


def test_decay_strength_is_deterministic_function_of_age_and_mentions() -> None:
    assert FAST.strength("pet", age=0, mentions=1) == 1.0
    assert FAST.strength("pet", age=10, mentions=1) == 0.5
    assert FAST.strength("pet", age=20, mentions=1) == 0.25
    assert FAST.strength("pet", age=20, mentions=3) == 0.75
    assert FAST.strength("pet", age=20, mentions=9) == 0.75
    assert FAST.strength("name", age=10_000, mentions=1) == 1.0


def test_rarely_mentioned_fact_forgotten_frequent_fact_kept(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles", decay=FAST)
    store.upsert_facts("u", {"name": "Lan", "pet": "mèo", "favorite_drink": "trà đào"})
    store.upsert_facts("u", {"favorite_drink": "trà đào"})
    store.upsert_facts("u", {"favorite_drink": "trà đào"})

    store.tick("u", turns=21)
    facts = store.read_facts("u")
    assert "pet" not in facts
    assert facts["favorite_drink"] == "trà đào" and facts["name"] == "Lan"

    store.tick("u", turns=1000)
    assert store.read_facts("u") == {"name": "Lan"}


def test_correction_resets_mentions(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles", decay=FAST)
    for _ in range(3):
        store.upsert_facts("u", {"location": "Huế"})
    assert store.read_meta("u")["facts"]["location"]["n"] == 3
    store.upsert_facts("u", {"location": "Đà Nẵng"})
    assert store.read_meta("u")["facts"]["location"]["n"] == 1


def test_decay_effect_on_recall_and_prompt(tmp_path: Path) -> None:
    """Cùng hội thoại: không decay vẫn nhớ thú cưng; decay gắt quên (dù fact còn đúng) nhưng prompt nhẹ hơn."""

    keep = _agent(tmp_path / "keep", threshold=0.7, decay=None)
    keep.profile_store.decay = None
    fast = _agent(tmp_path / "fast", threshold=0.7, decay=FAST)
    script = ["Mình tên là Lan. Mình nuôi một con mèo tên Mướp."] + [f"Hôm nay mình đọc tài liệu số {i}." for i in range(25)]
    for turn in script:
        keep.reply("u", "t", turn)
        fast.reply("u", "t", turn)

    q = "Tên mình là gì và mình nuôi con gì?"
    keep_ans = _norm(keep.reply("u", "fresh", q)["response"])
    fast_ans = _norm(fast.reply("u", "fresh", q)["response"])
    assert "lan" in keep_ans and "mèo" in keep_ans
    assert "lan" in fast_ans and "mèo" not in fast_ans
    assert fast.profile_store.file_size("u") < keep.profile_store.file_size("u")
    assert fast.prompt_token_usage("fresh") < keep.prompt_token_usage("fresh")
