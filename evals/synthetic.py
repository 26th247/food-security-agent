"""Synthetic question generation from food security report pages."""

from __future__ import annotations

import asyncio
import csv
import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pypdf import PdfReader

from evals.pipeline import DATA_DIR

logging.getLogger("pypdf").setLevel(logging.ERROR)

GENERATOR_MODEL = "openai:gpt-4o-mini"

generator_instructions = """
You generate realistic questions for a Somalia food security analysis agent.

The agent has three tools: list_reports, search_reports, and get_report. It
answers using IPC, FSNAU, and WFP reports.

Analyze the provided report page and write questions a real analyst might ask.

Use one of these personas for each question:
1. The Frustrated Beginner: non-technical language, explains a goal, is stuck.
2. The Hurried Analyst: fragments and keywords instead of full sentences.
3. The Context-Assumer: assumes the assistant knows the region or step already.
4. The Direct Inquirer: a straightforward technical question, conversational.

For each question also write a reference answer grounded only in the page, and
give the exact starting and ending line numbers from the numbered page where
the answer is found.

Rules:
1. Do not end questions with "based on this text" or "according to the document".
2. Do not make questions sound academic or like a technical writer wrote them.
3. The reference answer must be supported by the page and should be complete.
4. Line numbers must point to the lines that contain the answer.
""".strip()


class GeneratedQuestion(BaseModel):
    user_question: str = Field(description="A realistic user question")
    reference_answer: str = Field(
        description="Correct answer grounded in the report page"
    )
    line_number_start: int = Field(
        description="First line of the answer in the numbered page"
    )
    line_number_end: int = Field(
        description="Last line of the answer in the numbered page"
    )
    question_type: Literal[
        "frustrated_beginner",
        "hurried_analyst",
        "context_assumer",
        "direct_inquirer",
    ] = Field(description="Persona used to phrase the question")


class QuestionsResponse(BaseModel):
    questions: list[GeneratedQuestion]


class GeneratedQuestions(BaseModel):
    questions: list[GeneratedQuestion]
    filename: str
    page_number: int


def add_line_numbers(document: str) -> str:
    lines = document.splitlines()
    return "\n".join(f"{i + 1}: {line}" for i, line in enumerate(lines))


def create_user_prompt(content: str) -> str:
    number_of_questions = max(1, min(2, len(content) // 1500))
    return (
        f"Number of questions:\n{number_of_questions}\n\n"
        f"Document:\n{add_line_numbers(content)}"
    )


def create_generator_agent(model: str = GENERATOR_MODEL) -> Agent:
    return Agent(
        name="synthetic_questions",
        model=model,
        instructions=generator_instructions,
        output_type=QuestionsResponse,
    )


def load_report_pages(
    data_dir: Path | str = DATA_DIR,
    min_chars: int = 800,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read PDF pages with enough text to generate questions from."""
    pages: list[dict[str, Any]] = []

    for pdf in sorted(Path(data_dir).glob("*.pdf")):
        reader = PdfReader(str(pdf))
        for page_number, page in enumerate(reader.pages, 1):
            content = (page.extract_text() or "").strip()
            if len(content) < min_chars:
                continue
            pages.append(
                {
                    "filename": pdf.name,
                    "page_number": page_number,
                    "content": content,
                }
            )

    return pages[:limit] if limit else pages


async def generate_for_page(agent: Agent, page: dict[str, Any]):
    result = await agent.run(create_user_prompt(page["content"]))
    generated = GeneratedQuestions(
        questions=result.output.questions,
        filename=page["filename"],
        page_number=page["page_number"],
    )
    return generated, result.usage


async def map_progress(items: list, func, concurrency: int = 5, label: str = ""):
    """Map an async function with bounded concurrency and simple progress."""
    semaphore = asyncio.Semaphore(concurrency)

    async def run(item):
        async with semaphore:
            return await func(item)

    tasks = [asyncio.create_task(run(item)) for item in items]
    results = []

    for completed, future in enumerate(asyncio.as_completed(tasks), 1):
        results.append(await future)
        print(f"[{completed}/{len(tasks)}] {label} done")

    return results


def save_questions_csv(rows: list[dict[str, Any]], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "question",
        "reference_answer",
        "line_number_start",
        "line_number_end",
        "question_type",
        "filename",
        "page_number",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path
