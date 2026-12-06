"""Offline tests for the evaluation helpers."""

from evals.evaluate_judge import classification_metrics
from evals.llm_judge import format_judge_prompt


def test_classification_metrics_known_case():
    human = ["bad", "bad", "good", "good", "good"]
    llm = ["good", "bad", "bad", "good", "good"]

    metrics = classification_metrics(human, llm)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 2
    assert metrics["accuracy"] == 0.6
    assert metrics["precision_bad"] == 0.5
    assert metrics["recall_bad"] == 0.5


def test_classification_metrics_perfect():
    metrics = classification_metrics(["good", "bad"], ["good", "bad"])

    assert metrics["accuracy"] == 1.0
    assert metrics["precision_bad"] == 1.0
    assert metrics["recall_bad"] == 1.0


def test_judge_prompt_includes_question_answer_and_tools():
    entry = {
        "input": {"question": "What is driving hunger?"},
        "response": "Drought, per the IPC report.",
        "tools": [{"name": "search_reports", "args": {"query": "drought"}}],
    }

    prompt = format_judge_prompt(entry)

    assert "What is driving hunger?" in prompt
    assert "Drought, per the IPC report." in prompt
    assert "search_reports" in prompt


def test_judge_prompt_reads_structured_response():
    entry = {
        "input": {"question": "q"},
        "rag_response": {"answer": "structured answer"},
        "tools": [],
    }

    prompt = format_judge_prompt(entry)

    assert "structured answer" in prompt
