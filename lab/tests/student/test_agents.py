from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def make_config(tmp_path: Path) -> LabConfig:
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=85,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    root = tmp_path / "profiles"
    store = UserProfileStore(root)
    assert store.read_text("an") == ""
    assert store.file_size("an") == 0

    original = "# User\n- An học ở Bến Tre, thích nhạc ở Bến Tre.\n"
    path = store.write_text("an", original)
    store.write_text("AN", "# Hồ sơ riêng\n")
    assert path.name == "User.md"
    assert path.resolve().is_relative_to(root.resolve())
    assert store.edit_text("an", "Bến Tre", "Bạc Liêu") is True
    assert store.edit_text("an", "Cà Mau", "Vĩnh Long") is False

    reloaded = UserProfileStore(root)
    expected = original.replace("Bến Tre", "Bạc Liêu", 1)
    assert reloaded.read_text("an") == expected
    assert reloaded.file_size("an") == len(expected.encode("utf-8"))
    assert reloaded.read_text("AN") == "# Hồ sơ riêng\n"
    with pytest.raises(ValueError):
        store.write_text("../outside", "Không ghi vào đây")


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("study", "user", "Tên mình là Quỳnh Chi.")
    manager.append("other", "user", "Luồng độc lập.")

    history = []
    for i in range(12):
        text = f"Ghi chú số {i}. " + "Thiết kế hàng đợi cho dịch vụ mới. " * 12
        history.append({"role": "user", "content": text})
        manager.append("study", "user", text)

    context = manager.context("study")
    assert context["compactions"] >= 2
    assert context["messages"] == history[-2:]
    assert "Quỳnh Chi" in context["summary"]
    assert estimate_tokens(context["summary"]) < sum(estimate_tokens(item["content"]) for item in history[:-2])
    assert manager.context("other") == {
        "messages": [{"role": "user", "content": "Luồng độc lập."}],
        "summary": "",
        "compactions": 0,
    }


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    question = "Mình tên gì và hiện sống ở đâu?"
    for agent in (baseline, advanced):
        agent.reply("chi", "old", "Mình tên là Quỳnh Chi. Mình sống ở Bến Tre.")
        assert "Quỳnh Chi" in agent.reply("chi", "old", question)["response"]
        assert "Quỳnh Chi" not in agent.reply("other", "old", question)["response"]

    advanced.reply("chi", "correction", "Mình không còn ở Bến Tre mà đã chuyển đến Cà Mau.")
    advanced.reply("chi", "correction", "Mình đang ở Biên Hòa vài hôm để đi họp.")
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("chi", "fresh", question)["response"]
    assert "Quỳnh Chi" in answer and "Cà Mau" in answer
    assert "Bến Tre" not in answer and "Biên Hòa" not in answer
    assert "Bến Tre" not in advanced.reply("chi", "old", question)["response"]
    assert "Quỳnh Chi" not in baseline.reply("chi", "fresh", question)["response"]
    assert baseline.memory_file_size("chi") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        expected_tokens = 0
        for i in range(20):
            message = f"Bản ghi {i}. " + "Cần thử nghiệm lại hàng đợi khi dịch vụ nhận nhiều yêu cầu. " * 10
            result = agent.reply("tester", "stress", message)
            expected_tokens += estimate_tokens(message) + estimate_tokens(result["response"])
            assert result["prompt_tokens"] >= estimate_tokens(message)
        assert agent.token_usage("stress") == expected_tokens

    assert advanced.compaction_count("stress") > 0
    assert 0 < advanced.prompt_token_usage("stress") < baseline.prompt_token_usage("stress")


def test_extract_multiple_interests_without_treating_a_question_as_a_fact() -> None:
    message = "Tôi thích Rust, kiểm thử tự động và hệ phân tán. Tôi đang ở Vĩnh Long phải không?"
    assert extract_profile_updates(message) == {
        "interests": "Rust, kiểm thử tự động và hệ phân tán",
    }


def test_prompt_counts_current_message_once(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    message = "Chào bạn."
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    profile = "# User\n- **Tên**: Đồng Tâm\n"
    advanced.profile_store.write_text("reader", profile)

    user_tokens = estimate_tokens(message)
    assert baseline.reply("reader", "fresh", message)["prompt_tokens"] == user_tokens
    assert advanced.reply("reader", "fresh", message)["prompt_tokens"] == user_tokens + estimate_tokens(profile)
