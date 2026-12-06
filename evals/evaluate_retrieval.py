"""Evaluate retrieval quality for different chunking configurations."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from food_security_agent.tools import (  # noqa: E402
    REPORTS,
    build_index,
    detect_region,
    extract_text,
    sliding_window,
)
from evals.pipeline import DATA_DIR, EVALS_DIR  # noqa: E402

logging.getLogger("pypdf").setLevel(logging.ERROR)

CONFIGS = [(1000, 500), (1500, 750), (3000, 1500)]


def load_questions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["relevant"] = [
            name.strip()
            for name in row["relevant_filenames"].split(";")
            if name.strip()
        ]
    return rows


def load_texts() -> dict[str, str]:
    texts = {}
    for filename in REPORTS:
        path = DATA_DIR / filename
        if path.exists():
            texts[filename] = extract_text(path)
    return texts


def build_documents(texts: dict[str, str], size: int, step: int) -> list[dict]:
    documents = []
    for filename, meta in REPORTS.items():
        text = texts.get(filename)
        if not text:
            continue
        for chunk_id, chunk in enumerate(sliding_window(text, size=size, step=step)):
            documents.append(
                {
                    "filename": filename,
                    "source_org": meta["source_org"],
                    "title": meta["title"],
                    "publication_date": meta["publication_date"],
                    "region": detect_region(chunk),
                    "chunk_id": chunk_id,
                    "content": chunk,
                }
            )
    return documents


def retrieval_metrics(
    retrieved: list[str],
    relevant: list[str] | set[str],
    k: int = 5,
) -> dict:
    unique = []
    for filename in retrieved:
        if filename not in unique:
            unique.append(filename)
    unique = unique[:k]

    relevant = set(relevant)
    hits = [filename for filename in unique if filename in relevant]

    reciprocal_rank = 0.0
    for rank, filename in enumerate(unique, 1):
        if filename in relevant:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "hit": 1.0 if hits else 0.0,
        "recall": len(hits) / len(relevant) if relevant else 0.0,
        "reciprocal_rank": reciprocal_rank,
        "retrieved": unique,
    }


def evidence_metrics(
    results: list[dict],
    relevant: list[str] | set[str],
    phrase: str,
    k: int = 5,
) -> dict:
    """Did a relevant report chunk contain the evidence phrase, and at what rank."""
    relevant = set(relevant)
    needle = phrase.lower()

    for rank, result in enumerate(results[:k], 1):
        content = str(result.get("content") or "").lower()
        if result.get("filename") in relevant and needle in content:
            return {
                "hit": 1.0,
                "reciprocal_rank": 1.0 / rank,
                "rank": rank,
            }

    return {"hit": 0.0, "reciprocal_rank": 0.0, "rank": 0}


def evaluate(index, questions: list[dict], k: int) -> list[dict]:
    rows = []
    for question in questions:
        results = index.search(query=question["question"], num_results=k)
        retrieved = [
            result.get("filename") for result in results if result.get("filename")
        ]
        metrics = retrieval_metrics(retrieved, question["relevant"], k)
        evidence = evidence_metrics(
            results,
            question["relevant"],
            question["must_contain"],
            k,
        )
        rows.append(
            {
                "question": question["question"],
                "relevant": ";".join(question["relevant"]),
                "retrieved": ";".join(metrics["retrieved"]),
                "hit": metrics["hit"],
                "recall": metrics["recall"],
                "reciprocal_rank": metrics["reciprocal_rank"],
                "evidence_hit": evidence["hit"],
                "evidence_rank": evidence["rank"],
                "evidence_reciprocal_rank": evidence["reciprocal_rank"],
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    return {
        "questions": total,
        "hit_rate": sum(row["hit"] for row in rows) / total,
        "recall": sum(row["recall"] for row in rows) / total,
        "mrr": sum(row["reciprocal_rank"] for row in rows) / total,
        "evidence_hit": sum(row["evidence_hit"] for row in rows) / total,
        "evidence_mrr": sum(row["evidence_reciprocal_rank"] for row in rows) / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        default=str(EVALS_DIR / "retrieval_questions.csv"),
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--output",
        default=str(EVALS_DIR / "retrieval_results.csv"),
    )
    args = parser.parse_args()

    questions = load_questions(Path(args.questions))
    texts = load_texts()
    print(f"Loaded {len(texts)} reports and {len(questions)} questions")

    all_rows = []
    summary_rows = []

    for size, step in CONFIGS:
        documents = build_documents(texts, size, step)
        index = build_index(documents)
        rows = evaluate(index, questions, args.k)
        summary = summarize(rows)
        config = f"{size}/{step}"

        print(
            f"{config:<12} chunks {len(documents):>4} | "
            f"report hit@{args.k} {summary['hit_rate']:.2f} | "
            f"report MRR {summary['mrr']:.2f} | "
            f"evidence hit@{args.k} {summary['evidence_hit']:.2f} | "
            f"evidence MRR {summary['evidence_mrr']:.2f}"
        )

        summary_rows.append({"config": config, "chunks": len(documents), **summary})
        for row in rows:
            all_rows.append({"config": config, **row})

    output = Path(args.output)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    summary_path = output.with_name(f"{output.stem}_summary.csv")
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved {output} and {summary_path}")


if __name__ == "__main__":
    main()
