"""Compare LLM judge labels with human labels and report agreement."""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.llm_judge import (  # noqa: E402
    JUDGE_MODEL,
    create_log_judge_agent,
    judge_entry,
)
from evals.pipeline import cost_usd, load_json  # noqa: E402


def classification_metrics(human_labels: list[str], llm_labels: list[str]) -> dict:
    """Accuracy plus precision and recall for the bad class."""
    if len(human_labels) != len(llm_labels):
        raise ValueError("human and llm labels must have the same length")
    if not human_labels:
        raise ValueError("no labels to score")

    tp = sum(h == "bad" and p == "bad" for h, p in zip(human_labels, llm_labels))
    fp = sum(h == "good" and p == "bad" for h, p in zip(human_labels, llm_labels))
    fn = sum(h == "bad" and p == "good" for h, p in zip(human_labels, llm_labels))
    tn = sum(h == "good" and p == "good" for h, p in zip(human_labels, llm_labels))

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0

    return {
        "total": total,
        "accuracy": (tp + tn) / total,
        "precision_bad": precision,
        "recall_bad": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def print_summary(metrics: dict) -> None:
    print("\nAgreement with human labels")
    print(f"  accuracy:        {metrics['accuracy']:.1%}")
    print(f"  precision (bad): {metrics['precision_bad']:.1%}")
    print(f"  recall (bad):    {metrics['recall_bad']:.1%}")
    print("\nConfusion matrix (rows = human, cols = judge)")
    print("              judge bad   judge good")
    print(f"  human bad   {metrics['tp']:>9}   {metrics['fn']:>10}")
    print(f"  human good  {metrics['fp']:>9}   {metrics['tn']:>10}")


def answer_text(entry: dict) -> str:
    response = entry.get("response")
    if isinstance(response, str):
        return response
    rag_response = entry.get("rag_response")
    if isinstance(rag_response, dict):
        return str(rag_response.get("answer", rag_response))
    return str(rag_response or response or "")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        required=True,
        help="Labeled results file, for example evals/evals_run_2026-12-06_results.json",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    results = load_json(data_path)
    missing = [
        entry.get("input", {}).get("question", f"item {i}")
        for i, entry in enumerate(results)
        if entry.get("label") not in {"good", "bad"}
    ]
    if missing:
        print(f"{len(missing)} entries have no human label. Label them first:")
        for question in missing[:5]:
            print(f"  - {question}")
        raise SystemExit(1)

    judge = create_log_judge_agent()
    rows = []
    judge_cost = 0.0

    for i, entry in enumerate(results, 1):
        question = entry.get("input", {}).get("question", "")
        print(f"[{i}/{len(results)}] {question}")
        verdict, usage = await judge_entry(judge, entry)
        judge_cost += cost_usd(
            usage.input_tokens,
            usage.output_tokens,
            JUDGE_MODEL,
        )
        rows.append(
            {
                "question": question,
                "human_label": entry["label"],
                "human_comment": entry.get("comments", ""),
                "llm_label": verdict["label"],
                "llm_reasoning": verdict["reasoning"],
                "answer": answer_text(entry),
            }
        )

    metrics = classification_metrics(
        [row["human_label"] for row in rows],
        [row["llm_label"] for row in rows],
    )
    print_summary(metrics)
    print(f"\nJudge cost: ${judge_cost:.4f}")

    disagreements = [row for row in rows if row["human_label"] != row["llm_label"]]
    print(f"\nDisagreements: {len(disagreements)}")
    for row in disagreements:
        print(f"\n[{row['human_label']} -> {row['llm_label']}] {row['question']}")
        print(f"  human: {row['human_comment'] or '(no comment)'}")
        print(f"  judge: {row['llm_reasoning']}")

    out_path = data_path.with_name(f"{data_path.stem}_judged.csv")
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
