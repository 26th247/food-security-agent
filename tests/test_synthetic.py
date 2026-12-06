"""Offline tests for synthetic question generation and judges."""

from evals.synthetic import add_line_numbers, create_user_prompt
from evals.synthetic_judges import (
    format_correctness_prompt,
    format_trajectory_prompt,
)


def test_add_line_numbers():
    assert add_line_numbers("alpha\nbeta") == "1: alpha\n2: beta"


def test_create_user_prompt_includes_numbered_document():
    prompt = create_user_prompt("alpha\nbeta")

    assert "Number of questions:" in prompt
    assert "Document:" in prompt
    assert "1: alpha" in prompt
    assert "2: beta" in prompt


def test_correctness_prompt_includes_reference_and_answer():
    entry = {
        "input": {
            "question": "What is driving hunger?",
            "reference_answer": "Drought and conflict.",
        },
        "response": "Drought and conflict are the drivers.",
    }

    prompt = format_correctness_prompt(entry)

    assert "What is driving hunger?" in prompt
    assert "Drought and conflict." in prompt
    assert "Drought and conflict are the drivers." in prompt


def test_trajectory_prompt_lists_tool_calls():
    entry = {
        "input": {"question": "q"},
        "response": "a",
        "tools": [
            {"name": "search_reports", "args": {"query": "Bay"}},
            {"name": "get_report", "args": {"filename": "a.pdf"}},
        ],
    }

    prompt = format_trajectory_prompt(entry)

    assert "search_reports" in prompt
    assert "get_report" in prompt
    assert "a.pdf" in prompt
