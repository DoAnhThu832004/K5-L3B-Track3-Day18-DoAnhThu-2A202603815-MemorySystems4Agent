from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    DEFAULT_DECAY_POLICY,
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
    format_facts,
    is_question_or_request,
    parse_summary_facts,
    requested_fields,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline

        self.profile_store = UserProfileStore(self.config.state_dir / "profiles", decay=DEFAULT_DECAY_POLICY)
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting for one turn."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline path using User.md + compact memory."""


        self.profile_store.tick(user_id)

        candidates = extract_profile_candidates(message, min_confidence=self.config.confidence_threshold)
        if candidates:
            self.profile_store.upsert_facts(
                user_id,
                {k: v for k, (v, _) in candidates.items()},
                confidences={k: c for k, (_, c) in candidates.items()},
            )

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        response_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: profile + summary + recent messages."""

        profile_text = self.profile_store.prompt_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary)
            + sum(estimate_tokens(m.get("content", "")) for m in messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer from persisted User.md and compact context.

        Nguồn fact theo thứ tự ưu tiên: `User.md` (bền vững, đã áp dụng correction) rồi tới
        phần `Facts:` trong summary của thread hiện tại (lấp field profile chưa có).
        """

        if not is_question_or_request(message):
            return "Mình đã ghi nhớ thông tin của bạn."

        summary = str(self.compact_memory.context(thread_id).get("summary", ""))
        facts = parse_summary_facts(summary)
        facts.update(self.profile_store.active_facts(user_id))

        fields = requested_fields(message)
        answer = format_facts(facts, fields)
        if answer:
            missing = [PROFILE_FIELDS[k] for k in fields if k in PROFILE_FIELDS and not facts.get(k)]
            suffix = f" (chưa có thông tin: {', '.join(missing)})" if missing and len(fields) < len(PROFILE_FIELDS) else ""
            return "Theo hồ sơ của bạn: " + answer + "." + suffix

        raw_profile = self.profile_store.read_text(user_id).strip()
        if raw_profile and not facts:

            return raw_profile
        return "Mình chưa có thông tin đó trong hồ sơ của bạn."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
