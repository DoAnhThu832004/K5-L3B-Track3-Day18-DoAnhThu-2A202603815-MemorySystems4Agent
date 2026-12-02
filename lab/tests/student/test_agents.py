from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline config pointing state_dir to tmp_path."""

    base = load_config()
    return replace(
        base,
        state_dir=tmp_path,
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("u1") == ""

    written = store.write_text("u1", "Nơi ở: Hà Nội. Ghi chú: Hà Nội.")
    assert written == store.path_for("u1")
    assert store.edit_text("u1", "Hà Nội", "Đà Nẵng") is True
    assert store.read_text("u1") == "Nơi ở: Đà Nẵng. Ghi chú: Hà Nội."
    assert store.edit_text("u1", "Không tồn tại", "Huế") is False
    assert store.file_size("u1") == len("Nơi ở: Đà Nẵng. Ghi chú: Hà Nội.".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and early facts."""

    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("thread_1", "user", "Mình tên là Minh Anh.")
    for idx in range(6):
        manager.append("thread_1", "user", f"Tin nhắn dài số {idx}: " + ("nội dung kỹ thuật " * 12))

    ctx = manager.context("thread_1")
    assert manager.compaction_count("thread_1") > 0
    assert len(ctx["messages"]) == 2
    assert "minh anh" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("thread_2") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new instance/thread while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Thảo Vy. Mình làm data engineer."
    baseline.reply("user_x", "train_1", intro)
    advanced.reply("user_x", "train_1", intro)

    restarted = AdvancedAgent(cfg, force_offline=True)
    base_ans = _norm(baseline.reply("user_x", "fresh_1", "Mình tên gì và làm nghề gì?")["response"])
    adv_ans = _norm(restarted.reply("user_x", "fresh_1", "Mình tên gì và làm nghề gì?")["response"])

    assert "thảo vy" not in base_ans
    assert baseline.memory_file_size("user_x") == 0
    assert "thảo vy" in adv_ans and "data engineer" in adv_ans
    assert restarted.memory_file_size("user_x") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt token load of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(20):
        msg = f"Lượt {idx}: " + ("trao đổi chi tiết về kiến trúc hệ thống agent. " * 8)
        baseline.reply("reader", "long_thread", msg)
        advanced.reply("reader", "long_thread", msg)

    assert advanced.compaction_count("long_thread") > 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_correction_and_noise_isolation_outside_dataset(tmp_path: Path) -> None:
    """Verify correction replaces old location and ignores meeting/joke noise."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("u_extra", "t1", "Mình đang sống ở Cần Thơ. Mình làm kiểm thử phần mềm.")
    agent.reply("u_extra", "t1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Quy Nhơn.")
    agent.reply("u_extra", "t1", "Vinh chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_extra", "t1", "Thiết kế đồ họa chỉ là câu đùa, nghề của mình vẫn là kiểm thử phần mềm.")
    agent.reply("u_extra", "t2", "Mình có sống ở Cần Thơ không?")

    ans = _norm(agent.reply("u_extra", "t3", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "quy nhơn" in ans and "kiểm thử phần mềm" in ans
    assert "cần thơ" not in ans and "vinh" not in ans and "thiết kế đồ họa" not in ans


def test_recall_questions_never_overwrite_profile(tmp_path: Path) -> None:
    """Questions/requests without '?' must not be stored as facts (regression for corrupted User.md)."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("u_q", "learn", "Mình tên là Bảo Ngọc. Đồ uống yêu thích là trà đào. Mình đang sống ở Huế.")
    before = agent.profile_store.read_facts("u_q")

    for idx, question in enumerate(
        [
            "Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình.",
            "Tóm tắt ngắn về mình: tên và nơi ở hiện tại",
            "Cho mình biết mình nuôi con gì",
            "Mình còn ở Huế không",
        ]
    ):
        assert extract_profile_updates(question) == {}
        agent.reply("u_q", f"ask_{idx}", question)

    assert agent.profile_store.read_facts("u_q") == before
    ans = _norm(agent.reply("u_q", "final", "Tên, đồ uống yêu thích và nơi ở của mình là gì?")["response"])
    assert "bảo ngọc" in ans and "trà đào" in ans and "huế" in ans


def test_distinct_user_ids_never_share_profile_file(tmp_path: Path) -> None:
    """IDs that normalize to the same slug (or differ only by case) still get separate files."""

    store = UserProfileStore(tmp_path / "profiles")
    pairs = [("an nguyen", "an_nguyen"), ("anh@vn", "anh#vn"), ("User1", "user1")]
    for left, right in pairs:
        assert store.path_for(left) != store.path_for(right)
        assert str(store.path_for(left)).casefold() != str(store.path_for(right)).casefold()
    store.write_text("an nguyen", "A")
    store.write_text("an_nguyen", "B")
    assert store.read_text("an nguyen") == "A" and store.read_text("an_nguyen") == "B"
