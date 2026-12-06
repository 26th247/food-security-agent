"""Run the agent on every evaluation question and save raw results."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.pipeline import (  # noqa: E402
    EVALS_DIR,
    QUESTIONS_PATH,
    load_questions,
    run_agent_on_questions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=str(QUESTIONS_PATH))
    parser.add_argument("--output", default="")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    questions = load_questions(args.questions, args.limit)
    output = (
        Path(args.output)
        if args.output
        else EVALS_DIR / f"evals_run_{date.today().isoformat()}.json"
    )

    print(f"Running {len(questions)} questions")
    asyncio.run(run_agent_on_questions(questions, save_path=output))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
