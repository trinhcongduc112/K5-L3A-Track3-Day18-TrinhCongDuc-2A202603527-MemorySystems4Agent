from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any
from unicodedata import normalize

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _matching_facts(answer: str, expected: list[str]) -> int:
    normalized_answer = normalize("NFC", answer).casefold()
    return sum(normalize("NFC", fact).casefold() in normalized_answer for fact in expected if fact)


def recall_points(answer: str, expected: list[str]) -> float:
    matches = _matching_facts(answer, expected)
    if not matches:
        return 0.0
    return 1.0 if matches == len(expected) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Score coverage of the expected fact strings on a linear 0–5 scale."""
    return 5 * _matching_facts(answer, expected) / len(expected) if expected else 0.0


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {conversation["user_id"] for conversation in conversations}
    memory_before = sum(agent.memory_file_size(user_id) for user_id in users)
    threads = []
    recall_scores = []
    quality_scores = []
    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"conversation-{index}-training"
        threads.append(training_thread)
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)

        for question_index, recall in enumerate(conversation["recall_questions"]):
            recall_thread = f"conversation-{index}-recall-{question_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, recall["question"])["response"]
            expected = recall["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=mean(recall_scores) if recall_scores else 0.0,
        response_quality=mean(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user_id) for user_id in users) - memory_before,
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    values = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            row.recall_score,
            row.response_quality,
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(values, headers=headers, tablefmt="pipe", floatfmt=".3f")


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard", "conversations.json"),
        ("Long-Context Stress", "advanced_long_context.json"),
    )
    tables = []
    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        with TemporaryDirectory(prefix="day18-memory-") as directory:
            suite_state = Path(directory)
            rows = []
            for label, agent_type in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                local_config = replace(config, state_dir=suite_state / label, live_mode=False)
                agent = agent_type(local_config, force_offline=True)
                rows.append(run_agent_benchmark(label, agent, conversations, local_config))
            tables.append(f"## {title}\n\n{format_rows(rows)}")
    print("\n\n".join(tables))


def live_demo() -> None:
    """Compare the same synthetic recall case with and without a real model."""
    config = load_config(Path(__file__).resolve().parents[2])
    if not config.live_mode:
        raise SystemExit("Enable live mode with LLM_PROVIDER, LLM_MODEL and LAB_FORCE_OFFLINE=0.")

    lesson = "Mình tên là Thanh Lam. Mình sống ở Cao Bằng."
    question = "Mình tên gì và hiện sống ở đâu?"
    expected = ["Thanh Lam", "Cao Bằng"]
    print(f"Provider={config.model.provider} Model={config.model.model_name}")
    print("Synthetic example. Provider usage is reported for the recall turn only.")
    with TemporaryDirectory(prefix="day18-live-") as directory:
        for agent_type in (BaselineAgent, AdvancedAgent):
            for mode in ("offline", "live"):
                case_config = replace(config, state_dir=Path(directory) / agent_type.__name__ / mode)
                agent = agent_type(case_config, force_offline=mode == "offline")
                agent.reply("demo-user", "learning", lesson)
                # Evaluate a fresh thread and a fresh agent instance.
                result = agent_type(case_config, force_offline=mode == "offline").reply(
                    "demo-user", "recall", question
                )
                response = result["response"]
                recall = recall_points(response, expected)
                print(f"{agent_type.__name__} ({result['mode']}) recall={recall:.1f} "
                      f"estimated_prompt={result['prompt_tokens']} "
                      f"provider_input={result.get('provider_input_tokens')} "
                      f"provider_output={result.get('provider_output_tokens')}")
                print(response)


if __name__ == "__main__":
    parser = ArgumentParser(description="Offline memory benchmark and optional live comparison")
    parser.add_argument("--live-demo", action="store_true", help="Run the synthetic live/offline recall comparison")
    if parser.parse_args().live_demo:
        live_demo()
    else:
        main()
