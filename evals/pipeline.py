"""Shared helpers for the offline evaluation pipeline."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.cost_tracker import calculate_cost  # noqa: E402

from food_security_agent.agent import FoodSecurityAgentConfig, create_agent  # noqa: E402
from food_security_agent.tools import create_report_tools  # noqa: E402

EVALS_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
QUESTIONS_PATH = EVALS_DIR / "questions.csv"
MODEL = "openai:gpt-4o-mini"


def load_questions(path: Path | str = QUESTIONS_PATH, limit: int | None = None):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def build_agent():
    tools = create_report_tools(DATA_DIR, use_cache=True)
    return create_agent(FoodSecurityAgentConfig(model=MODEL), tools)


def collect_tool_calls(result):
    calls = []
    for message in result.new_messages():
        for part in message.parts:
            if getattr(part, "part_kind", None) != "tool-call":
                continue
            if part.tool_name == "final_result":
                continue
            calls.append({"name": part.tool_name, "args": part.args})
    return calls


def cost_usd(input_tokens, output_tokens, model: str = MODEL) -> float:
    return calculate_cost(
        model,
        input_tokens or 0,
        output_tokens or 0,
    )


async def run_agent_on_question(agent, row: dict):
    started = time.perf_counter()
    result = await agent.run(row["question"])
    elapsed = time.perf_counter() - started

    usage = result.usage
    return (
        {
            "input": {
                "question": row["question"],
                "group": row.get("group", ""),
                "type": row.get("type", ""),
            },
            "response": str(result.output),
            "tools": collect_tool_calls(result),
            "cost": cost_usd(usage.input_tokens, usage.output_tokens),
            "usage": {
                "input_tokens": usage.input_tokens or 0,
                "output_tokens": usage.output_tokens or 0,
            },
            "time_seconds": round(elapsed, 2),
        },
        usage,
    )


async def run_agent_on_questions(
    questions: list[dict],
    agent=None,
    save_path: Path | str | None = None,
):
    agent = agent or build_agent()
    entries = []
    total = len(questions)
    started = time.perf_counter()
    total_cost = 0.0

    for i, row in enumerate(questions, 1):
        print(f"\n[{i}/{total}] {row['question']}")
        try:
            entry, _ = await run_agent_on_question(agent, row)
            print(
                f"  cost ${entry['cost']:.4f} | {entry['time_seconds']:.1f}s "
                f"| tools {len(entry['tools'])}"
            )
        except Exception as exc:
            print(f"  ERROR: {exc}")
            entry = {
                "input": {**row},
                "response": f"Agent error: {exc}",
                "tools": [],
                "cost": 0.0,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "time_seconds": 0.0,
            }

        entries.append(entry)
        total_cost += entry["cost"]

        if save_path:
            save_json(save_path, entries)

    elapsed = time.perf_counter() - started
    print(
        f"\nRan {len(entries)} questions in {elapsed / 60:.1f}m, "
        f"cost ${total_cost:.4f}"
    )
    return entries


def save_json(path: Path | str, data) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def load_json(path: Path | str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
