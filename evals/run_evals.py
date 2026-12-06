"""Run the agent, judge every answer, and report overall quality."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.llm_judge import (  # noqa: E402
    JUDGE_MODEL,
    create_log_judge_agent,
    judge_entry,
)
from evals.pipeline import (  # noqa: E402
    EVALS_DIR,
    QUESTIONS_PATH,
    build_agent,
    cost_usd,
    load_questions,
    run_agent_on_questions,
    save_json,
)


def report(entries, agent_seconds, judge_seconds):
    total = len(entries)
    good = sum(1 for entry in entries if entry.get("label") == "good")
    bad = total - good
    pct_good = good / total * 100 if total else 0.0

    agent_cost = sum(entry.get("cost", 0.0) for entry in entries)
    judge_cost = sum(entry.get("judge_cost", 0.0) for entry in entries)

    tool_counts = [len(entry.get("tools") or []) for entry in entries]
    avg_tools = sum(tool_counts) / total if total else 0.0
    max_tools = max(tool_counts) if tool_counts else 0
    heavy = [
        entry["input"]["question"]
        for entry in entries
        if len(entry.get("tools") or []) == max_tools and max_tools > 0
    ][:3]

    print(
        f"\nResults: {good}/{total} good ({pct_good:.1f}%), "
        f"{bad}/{total} bad ({100 - pct_good:.1f}%)"
    )
    print(
        f"Cost:  agent ${agent_cost:.4f}, judge ${judge_cost:.4f}, "
        f"total ${agent_cost + judge_cost:.4f}"
    )
    print(
        f"Time:  agent {agent_seconds / 60:.1f}m, judge {judge_seconds / 60:.1f}m, "
        f"total {(agent_seconds + judge_seconds) / 60:.1f}m"
    )
    print(
        f"Tools: average {avg_tools:.1f} per question, max {max_tools}"
    )

    if heavy:
        print("Longest trajectories:")
        for question in heavy:
            print(f"  - {question}")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=str(QUESTIONS_PATH))
    parser.add_argument("--output", default="")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    questions = load_questions(args.questions, args.limit)
    output = (
        Path(args.output)
        if args.output
        else EVALS_DIR / f"evals_run_{date.today().isoformat()}_judged.json"
    )

    print(f"Running agent on {len(questions)} questions")
    agent = build_agent()
    started = time.perf_counter()
    entries = await run_agent_on_questions(questions, agent=agent)
    agent_seconds = time.perf_counter() - started

    judge = create_log_judge_agent()
    judged = []
    started = time.perf_counter()

    for i, entry in enumerate(entries, 1):
        question = entry["input"]["question"]
        print(f"\n[{i}/{len(entries)}] Judging: {question}")
        try:
            verdict, usage = await judge_entry(judge, entry)
            judge_cost = cost_usd(
                usage.input_tokens,
                usage.output_tokens,
                JUDGE_MODEL,
            )
            print(
                f"  {verdict['label'].upper()} | judge cost ${judge_cost:.4f}"
            )
        except Exception as exc:
            print(f"  ERROR judging: {exc}")
            verdict = {"label": "bad", "reasoning": f"Judge error: {exc}"}
            judge_cost = 0.0

        judged.append({**entry, **verdict, "judge_cost": judge_cost})

    judge_seconds = time.perf_counter() - started
    save_json(output, judged)

    report(judged, agent_seconds, judge_seconds)
    print(f"\nSaved {output}")


if __name__ == "__main__":
    asyncio.run(main())
