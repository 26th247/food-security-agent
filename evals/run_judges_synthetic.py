"""Run the three synthetic judges and save the judged results."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.pipeline import EVALS_DIR, cost_usd, load_json, save_json  # noqa: E402
from evals.synthetic import map_progress  # noqa: E402
from evals.synthetic_judges import (  # noqa: E402
    JUDGE_MODEL,
    create_correctness_judge,
    create_instruction_judge,
    create_trajectory_judge,
    format_correctness_prompt,
    format_instruction_prompt,
    format_trajectory_prompt,
)

JUDGE_KEYS = [
    "judge_answer_correctness",
    "judge_instruction_following",
    "judge_trajectory",
]


async def judge_entry(entry: dict, judges: dict):
    specs = [
        (
            "judge_answer_correctness",
            judges["correctness"],
            format_correctness_prompt,
            {"reasoning": "Judge error", "score": "bad"},
        ),
        (
            "judge_instruction_following",
            judges["instruction"],
            format_instruction_prompt,
            {"reasoning": "Judge error", "score": "bad"},
        ),
        (
            "judge_trajectory",
            judges["trajectory"],
            format_trajectory_prompt,
            {"reasoning": "Judge error", "score": "bad", "suggestion": ""},
        ),
    ]

    async def run(spec):
        key, agent, formatter, fallback = spec
        try:
            result = await agent.run(formatter(entry))
            return key, result.output.model_dump(), result.usage
        except Exception as exc:
            data = dict(fallback)
            data["reasoning"] = f"Error: {exc}"
            return key, data, None

    results = await asyncio.gather(*(run(spec) for spec in specs))
    judged = {key: data for key, data, _ in results}
    cost = sum(
        cost_usd(usage.input_tokens, usage.output_tokens, JUDGE_MODEL)
        for _, _, usage in results
        if usage is not None
    )
    return judged, cost


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        required=True,
        help="Synthetic results file, for example evals_run_2026-12-06_synthetic.json",
    )
    parser.add_argument("--output", default="")
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args()

    data_path = Path(args.data)
    entries = load_json(data_path)
    output = (
        Path(args.output)
        if args.output
        else data_path.with_name(f"{data_path.stem}_judged.json")
    )

    judges = {
        "correctness": create_correctness_judge(),
        "instruction": create_instruction_judge(),
        "trajectory": create_trajectory_judge(),
    }

    started = time.perf_counter()

    async def process(entry):
        judged, cost = await judge_entry(entry, judges)
        return {**entry, **judged, "judge_cost": cost}

    print(f"Judging {len(entries)} synthetic results")
    results = await map_progress(
        entries,
        process,
        concurrency=args.concurrency,
        label="entries",
    )
    elapsed = time.perf_counter() - started
    save_json(output, results)

    total_cost = sum(entry.get("judge_cost", 0.0) for entry in results)
    print(f"\nJudged {len(results)} results in {elapsed / 60:.1f}m, cost ${total_cost:.4f}")

    for key in JUDGE_KEYS:
        good = sum(1 for entry in results if entry[key]["score"] == "good")
        bad = len(results) - good
        print(f"{key}: {good} good, {bad} bad")

    print(f"Saved {output}")


if __name__ == "__main__":
    asyncio.run(main())
