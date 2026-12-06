"""Offline tests for retrieval metrics."""

from evals.evaluate_retrieval import evidence_metrics, retrieval_metrics


def test_retrieval_metrics_hit_and_rank():
    metrics = retrieval_metrics(
        ["a.pdf", "b.pdf", "a.pdf"],
        ["b.pdf"],
        k=5,
    )

    assert metrics["hit"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["reciprocal_rank"] == 0.5
    assert metrics["retrieved"] == ["a.pdf", "b.pdf"]


def test_retrieval_metrics_miss():
    metrics = retrieval_metrics(["a.pdf", "b.pdf"], ["c.pdf"], k=5)

    assert metrics["hit"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["reciprocal_rank"] == 0.0


def test_retrieval_metrics_multiple_relevant():
    metrics = retrieval_metrics(
        ["a.pdf", "b.pdf", "c.pdf"],
        ["a.pdf", "b.pdf"],
        k=5,
    )

    assert metrics["hit"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["reciprocal_rank"] == 1.0


def test_evidence_metrics_finds_phrase_in_relevant_chunk():
    results = [
        {"filename": "a.pdf", "content": "something else"},
        {"filename": "b.pdf", "content": "the Minimum Expenditure Basket"},
    ]

    metrics = evidence_metrics(results, ["b.pdf"], "Minimum Expenditure Basket")

    assert metrics["hit"] == 1.0
    assert metrics["rank"] == 2
    assert metrics["reciprocal_rank"] == 0.5


def test_evidence_metrics_ignores_phrase_in_wrong_report():
    results = [{"filename": "a.pdf", "content": "the Minimum Expenditure Basket"}]

    metrics = evidence_metrics(results, ["b.pdf"], "Minimum Expenditure Basket")

    assert metrics["hit"] == 0.0
    assert metrics["rank"] == 0
