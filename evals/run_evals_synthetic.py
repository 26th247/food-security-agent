"""Run the agent on every synthetic question and save the results."""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.pipeline import (  # noqa: E402
    DATA_DIR,
    EVALS_DIR,
    MODEL,
    collect_tool_calls,
    cost_usd,
    save_json,
)
from evals.synthetic import map_progress  # noqa: E402

from food_security_agent.agent import FoodSecurityAgentConfig, create_agent  # noqa: E402
from food_security_agent.tools import create_report_tools  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        default=str(EVALS_DIR / "questions_generated.csv"),
    )
    parser.add_argument("--output", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    rows = load_rows(Path(args.questions))
    if args.limit:
        rows = rows[: args.limit]

    output = (
        Path(args.output)
        if args.output
        else EVALS_DIR / f"evals_run_{date.today().isoformat()}_synthetic.json"
    )

    tools = create_report_tools(DATA_DIR, use_cache=True)
    started = time.perf_counter()

    async def process(row):
        question = row["question"]
        try:
            agent = create_agent(FoodSecurityAgentConfig(model=MODEL), tools)
            t0 = time.perf_counter()
            result = await agent.run(question)
            elapsed = time.perf_counter() - t0
            usage = result.usage
            return {
                "input": row,
                "response": str(result.output),
                "tools": collect_tool_calls(result),
                "cost": cost_usd(usage.input_tokens, usage.output_tokens),
                "usage": {
                    "input_tokens": usage.input_tokens or 0,
                    "output_tokens": usage.output_tokens or 0,
                },
                "time_seconds": round(elapsed, 2),
            }
        except Exception as exc:
            return {
                "input": row,
                "response": f"Agent error: {exc}",
                "tools": [],
                "cost": 0.0,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "time_seconds": 0.0,
                "error": str(exc),
            }

    print(f"Running agent on {len(rows)} synthetic questions")
    results = await map_progress(
        rows,
        process,
        concurrency=args.concurrency,
        label="questions",
    )
    elapsed = time.perf_counter() - started
    save_json(output, results)

    errors = sum(1 for entry in results if entry.get("error"))
    total_cost = sum(entry["cost"] for entry in results)
    print(
        f"\nTotal {len(results)} questions, errors {errors}, "
        f"cost ${total_cost:.4f}, time {elapsed / 60:.1f}m"
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    asyncio.run(main())
