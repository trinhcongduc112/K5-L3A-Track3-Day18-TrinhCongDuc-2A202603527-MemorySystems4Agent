from dataclasses import replace
from types import SimpleNamespace

import pytest

import agent_advanced
import agent_baseline
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from test_agents import make_config


def test_confidence_threshold_controls_persisted_corrections(monkeypatch, tmp_path):
    monkeypatch.delenv("LAB_PROFILE_TTL_SECONDS", raising=False)
    base = make_config(tmp_path)
    results = {}
    for threshold in (0.4, 0.7):
        config = replace(base, state_dir=tmp_path / str(threshold), confidence_threshold=threshold)
        agent = AdvancedAgent(config, force_offline=True)
        agent.reply("reader", "learn", "Mình sống ở Cà Mau.")
        agent.reply("reader", "learn", "Hình như mình đang ở Cao Bằng.")
        restart = AdvancedAgent(config, force_offline=True)
        results[threshold] = restart.reply("reader", "new", "Mình đang ở đâu?")["response"]

        agent.reply("reader", "learn", "Tôi đã chuyển đến Sa Đéc.")
        assert "Sa Đéc" in restart.reply("reader", "newer", "Mình đang ở đâu?")["response"]

    assert "Cao Bằng" in results[0.4] and "Cà Mau" not in results[0.4]
    assert "Cà Mau" in results[0.7] and "Cao Bằng" not in results[0.7]


def test_decay_uses_fact_age_and_confirmation_refreshes_only_that_fact(monkeypatch, tmp_path):
    config = make_config(tmp_path)
    monkeypatch.delenv("LAB_PROFILE_TTL_SECONDS", raising=False)
    control = AdvancedAgent(replace(config, state_dir=tmp_path / "control"), force_offline=True)
    monkeypatch.setenv("LAB_PROFILE_TTL_SECONDS", "10")
    agent = AdvancedAgent(config, force_offline=True)
    now = 1000.0
    agent.profile_store.clock = lambda: now
    lesson = "Mình tên là An Nguyên. Mình sống ở Bạc Liêu."
    question = "Mình tên gì và đang ở đâu?"
    for subject in (agent, control):
        subject.reply("reader", "learn", lesson)
    for _ in range(3):
        agent.reply("reader", "learn", "Ghi chú kiến trúc hệ thống. " * 20)
    assert agent.compaction_count("learn") > 0

    now += 6
    agent.reply("reader", "confirm", "Mình tên là An Nguyên.")
    agent.reply("other", "learn", "Mình sống ở Sóc Trăng.")
    now += 3
    assert "Bạc Liêu" in agent.reply("reader", "before", question)["response"]

    now += 1
    restart = AdvancedAgent(config, force_offline=True)
    restart.profile_store.clock = lambda: now
    restarted_answer = restart.reply("reader", "restarted", question)["response"]
    assert "An Nguyên" in restarted_answer and "Bạc Liêu" not in restarted_answer

    answer = agent.reply("reader", "learn", question)["response"]
    assert "An Nguyên" in answer and "Bạc Liêu" not in answer
    assert agent.compaction_count("learn") > 0
    assert "Bạc Liêu" in control.reply("reader", "fresh", question)["response"]
    assert "Sóc Trăng" in agent.reply("other", "fresh", question)["response"]
    assert "Bạc Liêu" not in agent.profile_store.read_text("reader")

    now += 6
    assert "An Nguyên" not in restart.reply("reader", "expired", question)["response"]


def test_live_dispatch_sends_scoped_context_and_tracks_provider_usage(monkeypatch, tmp_path):
    monkeypatch.delenv("LAB_PROFILE_TTL_SECONDS", raising=False)
    config = replace(make_config(tmp_path), live_mode=True)
    calls = []

    class Model:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(
                content="Phản hồi thử.",
                usage_metadata={"input_tokens": 15, "output_tokens": 3},
            )

    def build(provider_config):
        assert provider_config is config.model
        return Model()

    monkeypatch.setattr(agent_baseline, "build_chat_model", build)
    monkeypatch.setattr(agent_advanced, "build_chat_model", build)
    for agent_type in (BaselineAgent, AdvancedAgent):
        assert agent_type(config, force_offline=True).reply("user", "test", "Chào")["mode"] == "offline"
        agent = agent_type(config)
        agent.reply("user", "old", "Mình tên là Tuyết Minh.")
        result = agent.reply("user", "new", "Mình tên gì?")
        assert result["mode"] == "live"
        assert result["provider_input_tokens"] == 15 and result["provider_output_tokens"] == 3
        assert calls[-1][-1] == ("user", "Mình tên gì?")
        assert ("Tuyết Minh" in calls[-1][0][1]) == (agent_type is AdvancedAgent)
        agent.reply("other", "old", "Mình tên gì?")
        assert all("Tuyết Minh" not in text for _, text in calls[-1])


def test_live_retry_does_not_append_the_failed_message_twice(monkeypatch, tmp_path):
    monkeypatch.delenv("LAB_PROFILE_TTL_SECONDS", raising=False)
    config = replace(make_config(tmp_path), live_mode=True)
    message = "Tin nhắn kiểm tra retry."
    calls = []

    class Model:
        def invoke(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                raise TimeoutError("Simulated timeout")
            return SimpleNamespace(content="Đã nhận.")

    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda _: Model())
    agent = AdvancedAgent(config)
    with pytest.raises(TimeoutError):
        agent.reply("user", "thread", message)
    assert agent.token_usage("thread") == 0
    assert agent.prompt_token_usage("thread") == 0
    agent.reply("user", "thread", message)
    assert calls[0] == calls[1]
