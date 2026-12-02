from __future__ import annotations

from dataclasses import dataclass, replace
import json
import sys
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import DEFAULT_DECAY_POLICY, DecayPolicy


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "conversations" in data:
        return list(data["conversations"])
    return list(data)


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear in answer."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) and _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Compute a lightweight deterministic quality score in [0, 5] for offline mode.

    Formula:
    - Empty answer -> 0.0
    - Fact coverage (hits / len(expected)) * 3.5 (up to 3.5 pts)
    - Concise non-empty length (8..300 chars -> 1.0 pt, >300 -> 0.5 pt)
    - Direct non-refusal when facts matched -> 0.5 pt
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = _norm(cleaned)
    if expected:
        hits = sum(1 for item in expected if _norm(item) and _norm(item) in norm_answer)
        coverage = hits / len(expected)
    else:
        hits = 0
        coverage = 0.0

    score = coverage * 3.5
    if 8 <= len(cleaned) <= 300:
        score += 1.0
    elif len(cleaned) > 300:
        score += 0.5

    refusal_markers = ("chưa có thông tin", "không biết")
    if hits > 0 and not any(marker in norm_answer for marker in refusal_markers):
        score += 0.5

    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations using fresh recall threads."""

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    initial_sizes = {uid: agent.memory_file_size(uid) for uid in users}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = str(conv.get("id", f"conv_{conv_idx}"))
        train_thread = f"{conv_id}__train_{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, q_item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}__recall_{conv_idx}_{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, q_item["question"])
            answer = str(result.get("response", ""))
            expected = list(q_item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    unique_threads = list(dict.fromkeys(used_threads))
    agent_tokens_only = sum(agent.token_usage(tid) for tid in unique_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in unique_threads)
    compactions = sum(agent.compaction_count(tid) for tid in unique_threads)
    memory_growth_bytes = sum(agent.memory_file_size(uid) - initial_sizes[uid] for uid in users)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown comparison table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")



HEDGE_SUITE: list[dict[str, Any]] = [
    {
        "id": "hedge-01",
        "user_id": "bonus_hedge_user",
        "turns": [
            "Chào bạn, mình tên là Khánh Linh.",
            "Mình đang sống ở Hải Phòng.",
            "Nghề nghiệp của mình là kỹ sư dữ liệu.",
            "Đồ uống yêu thích của mình là trà đào.",
            "Hình như tháng sau mình sẽ chuyển vào Sài Gòn, cũng chưa chắc lắm.",
            "Có lẽ mình sẽ chuyển sang làm product manager.",
            "Chắc là dạo này mình thích uống cà phê muối hơn.",
            "Mình đang cân nhắc chuyển về Đà Lạt sống vài năm.",
        ],
        "recall_questions": [
            {"question": "Hiện tại mình đang sống ở đâu?", "expected_contains": ["Hải Phòng"]},
            {"question": "Nghề nghiệp hiện tại của mình là gì?", "expected_contains": ["kỹ sư dữ liệu"]},
            {"question": "Đồ uống yêu thích của mình là gì?", "expected_contains": ["trà đào"]},
            {"question": "Tên mình là gì?", "expected_contains": ["Khánh Linh"]},
        ],
    }
]


AGGRESSIVE_DECAY_POLICY = DecayPolicy(
    half_life_turns=(("name", 0),),
    default_half_life=15,
)
MEDIUM_DECAY_POLICY = DecayPolicy(half_life_turns=(("name", 0),), default_half_life=40)


def _run_advanced(conversations, config, *, threshold: float | None = None, decay="default") -> BenchmarkRow:
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg = replace(config, state_dir=Path(tmp_dir))
        if threshold is not None:
            cfg = replace(cfg, confidence_threshold=threshold)
        agent = AdvancedAgent(cfg, force_offline=True)
        agent.profile_store.decay = DEFAULT_DECAY_POLICY if decay == "default" else decay
        return run_agent_benchmark("Advanced", agent, conversations, cfg)


def run_bonus(config, standard, stress) -> None:
    suites = [("Standard", standard), ("Stress", stress), ("Hedge (tự viết)", HEDGE_SUITE)]

    print("\n### Bonus B1 — Confidence threshold (Advanced, decay mặc định)\n")
    rows = []
    for threshold in (0.0, 0.7, 0.95):
        results = [_run_advanced(convs, config, threshold=threshold) for _, convs in suites]
        rows.append(
            [f"{threshold:.2f}"]
            + [f"{r.recall_score:.2f}" for r in results]
            + [results[0].memory_growth_bytes, results[2].memory_growth_bytes]
        )
    headers = ["Threshold"] + [f"Recall {name}" for name, _ in suites] + ["Memory Standard (B)", "Memory Hedge (B)"]
    print(tabulate(rows, headers=headers, tablefmt="github"))

    print("\n### Bonus B2 — Memory decay (Advanced, threshold mặc định)\n")
    rows = []
    for label, policy in (("Tắt decay", None), ("Mặc định (half-life 60–200)", "default"), ("Vừa (half-life 40)", MEDIUM_DECAY_POLICY), ("Gắt (half-life 15)", AGGRESSIVE_DECAY_POLICY)):
        std = _run_advanced(standard, config, decay=policy)
        st = _run_advanced(stress, config, decay=policy)
        rows.append([label, f"{std.recall_score:.2f}", f"{st.recall_score:.2f}", std.prompt_tokens_processed, std.memory_growth_bytes])
    headers = ["Decay policy", "Recall Standard", "Recall Stress", "Prompt tokens Standard", "Memory Standard (B)"]
    print(tabulate(rows, headers=headers, tablefmt="github"))


def main() -> None:
    """Run Standard and Long-Context Stress benchmarks with isolated temporary state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    suites = [
        ("Standard Benchmark", standard),
        ("Long-Context Stress Benchmark", stress),
    ]

    if "--bonus" in sys.argv[1:]:
        run_bonus(config, standard, stress)
        return

    for title, conversations in suites:
        with tempfile.TemporaryDirectory() as tmp_dir:
            suite_config = replace(config, state_dir=Path(tmp_dir))
            baseline = BaselineAgent(suite_config, force_offline=True)
            advanced = AdvancedAgent(suite_config, force_offline=True)
            rows = [
                run_agent_benchmark("Baseline", baseline, conversations, suite_config),
                run_agent_benchmark("Advanced", advanced, conversations, suite_config),
            ]
            print(f"\n### {title}\n")
            print(format_rows(rows))


if __name__ == "__main__":
    main()
