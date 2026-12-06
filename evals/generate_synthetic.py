"""Generate synthetic questions and reference answers from report pages."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.pipeline import EVALS_DIR, cost_usd  # noqa: E402
from evals.synthetic import (  # noqa: E402
    GENERATOR_MODEL,
    create_generator_agent,
    generate_for_page,
    load_report_pages,
    map_progress,
    save_questions_csv,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Limit pages")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--output", default=str(EVALS_DIR / "questions_generated.csv"))
    args = parser.parse_args()

    pages = load_report_pages(limit=args.limit)
    print(f"Generating questions from {len(pages)} report pages")

    agent = create_generator_agent()
    rows = []
    total_cost = 0.0
    started = time.perf_counter()

    async def process(page):
        try:
            generated, usage = await generate_for_page(agent, page)
        except Exception as exc:
            print(f"  ERROR {page['filename']} page {page['page_number']}: {exc}")
            return [], 0.0

        page_rows = [
            {
                "question": q.user_question,
                "reference_answer": q.reference_answer,
                "line_number_start": q.line_number_start,
                "line_number_end": q.line_number_end,
                "question_type": q.question_type,
                "filename": generated.filename,
                "page_number": generated.page_number,
            }
            for q in generated.questions
        ]
        page_cost = cost_usd(
            usage.input_tokens,
            usage.output_tokens,
            GENERATOR_MODEL,
        )
        return page_rows, page_cost

    results = asyncio.run(
        map_progress(pages, process, concurrency=args.concurrency, label="pages")
    )

    for page_rows, page_cost in results:
        rows.extend(page_rows)
        total_cost += page_cost

    elapsed = time.perf_counter() - started
    output = save_questions_csv(rows, args.output)

    print(
        f"\nGenerated {len(rows)} questions from {len(pages)} pages "
        f"in {elapsed / 60:.1f}m, cost ${total_cost:.4f}"
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
