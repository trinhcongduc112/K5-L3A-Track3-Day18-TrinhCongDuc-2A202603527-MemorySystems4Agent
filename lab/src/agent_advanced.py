from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from os import getenv
from typing import Any

from agent_baseline import LIVE_INSTRUCTIONS, invoke_live
from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    facts_from_messages,
    profile_updates_at_confidence,
    read_fact_lines,
    scoped_thread_id,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Combine compact conversation history with a persistent user profile."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        ttl = getenv("LAB_PROFILE_TTL_SECONDS")
        self.profile_store = UserProfileStore(
            self.config.state_dir / "profiles",
            ttl_seconds=float(ttl) if ttl else None,
        )
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            # Keep the current user message verbatim for each prompt.
            keep_messages=max(1, self.config.compact_keep_messages),
        )
        self.thread_tokens: dict[str, int] = defaultdict(int)
        self.thread_prompt_tokens: dict[str, int] = defaultdict(int)
        self._threads: dict[str, set[str]] = defaultdict(set)
        self._profile_fields: dict[str, set[str]] = {}
        self.langchain_agent = None if force_offline or not self.config.live_mode else self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._threads.get(thread_id, ()))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._prepare_profile(user_id, thread_id, message)
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self._record_reply(key, thread_id, message, response, prompt_tokens)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _prepare_profile(self, user_id: str, thread_id: str, message: str) -> str:
        self.profile_store.path_for(user_id)
        updates = profile_updates_at_confidence(message, self.config.confidence_threshold)
        if self.profile_store.ttl_seconds is not None:
            expired = self.profile_store.expire_facts(user_id)
            active_fields = read_fact_lines(self.profile_store.profile_context(user_id)).keys()
            if expired or self._profile_fields.get(user_id, set()) - active_fields:
                # Remove old copies from the session even if another instance expired the profile.
                for existing_thread in self._threads:
                    self.compact_memory.forget_context(scoped_thread_id(user_id, existing_thread))
            self._profile_fields[user_id] = active_fields | updates.keys()
        self.profile_store.update_facts(user_id, updates)
        return scoped_thread_id(user_id, thread_id)

    def _record_reply(self, key: str, thread_id: str, message: str, response: str, prompt_tokens: int) -> None:
        self.compact_memory.append(key, "assistant", response)
        self._threads[thread_id].add(key)
        self.thread_tokens[thread_id] += estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] += prompt_tokens

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(scoped_thread_id(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.profile_context(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(item["content"]) for item in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        context = self.compact_memory.context(scoped_thread_id(user_id, thread_id))
        facts = read_fact_lines(context["summary"])
        facts.update(facts_from_messages(context["messages"]))
        # The current profile can contain a correction from another thread.
        facts.update(read_fact_lines(self.profile_store.profile_context(user_id)))
        return answer_from_facts(message, facts)

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._prepare_profile(user_id, thread_id, message)
        had_context = key in self.compact_memory.state
        previous = self.compact_memory.context(key)
        self.compact_memory.append(key, "user", message)
        context = self.compact_memory.context(key)
        prompt = [{"role": "system", "content": LIVE_INSTRUCTIONS}]
        profile = self.profile_store.profile_context(user_id)
        if profile:
            prompt.append({"role": "system", "content": f"Hồ sơ hiện tại:\n{profile}"})
        if context["summary"]:
            prompt.append({"role": "system", "content": f"Tóm tắt hội thoại:\n{context['summary']}"})
        # Providers can require a single leading system message.
        system = "\n\n".join(item["content"] for item in prompt)
        prompt = [{"role": "system", "content": system}, *context["messages"]]
        try:
            result = invoke_live(self.langchain_agent, prompt)
        except Exception:
            if had_context:
                self.compact_memory.state[key] = previous
            else:
                self.compact_memory.state.pop(key, None)
            raise
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in prompt)
        self._record_reply(key, thread_id, message, result["response"], prompt_tokens)
        return {**result, "prompt_tokens": prompt_tokens}
