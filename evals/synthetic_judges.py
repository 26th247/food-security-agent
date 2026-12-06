"""Three focused judges for synthetic evaluation results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from food_security_agent.agent import DEFAULT_INSTRUCTIONS

JUDGE_MODEL = "openai:gpt-4o-mini"


class CorrectnessResult(BaseModel):
    reasoning: str = Field(
        description="Whether the agent answer contains the reference answer's core facts."
    )
    score: Literal["good", "bad"]


class InstructionFollowingResult(BaseModel):
    reasoning: str = Field(
        description="Whether the agent followed its instructions and evidence rules."
    )
    score: Literal["good", "bad"]


class TrajectoryResult(BaseModel):
    reasoning: str = Field(
        description="Whether the tool-call sequence was reasonably efficient."
    )
    score: Literal["good", "bad"]
    suggestion: str = Field(
        description="Concrete improvement, or 'none' if the trajectory was fine."
    )


CORRECTNESS_INSTRUCTIONS = """
You compare an AI agent's answer with a reference answer generated from a
Somalia food security report page.

Mark "good" if the agent's answer semantically contains the core information
from the reference answer. It does not need to be word-for-word. Extra correct
information is fine.

Mark "bad" if the core facts are missing or contradicted.
""".strip()

CORRECTNESS_PROMPT = """
User question:
{question}

Reference answer (ground truth):
{reference_answer}

Agent answer:
{agent_answer}
""".strip()

INSTRUCTION_INSTRUCTIONS = """
You check whether a food security agent followed its evidence rules.

The agent has IPC, FSNAU, and WFP reports, including the CFSVA 2026, Post Gu,
and Post Deyr analyses. Do not call a report invented when it is one of these
sources.

Mark "good" if:
- It cites at least one named report (IPC, FSNAU, WFP, CFSVA, Post Gu, Post
  Deyr) or publication date for its main claims.
- It stays on Somalia food security and refuses out-of-scope questions.
- Numbers are attributed to a named report.
- It says evidence is missing only when the reports do not cover it.

Mark "bad" if:
- It makes main claims with no source at all.
- It invents external tools, integrations, or data sources.
- It answers a general ML or unrelated question instead of refusing.
- It fabricates numbers or contradicts the reports.

Do not require a citation on every sentence. A clear report attribution is
enough. Do not penalize extra correct detail.
""".strip()

INSTRUCTION_PROMPT = """
=== AGENT INSTRUCTIONS ===
{instructions}

=== USER QUESTION ===
{question}

=== AGENT ANSWER ===
{agent_answer}

=== TOOL CALLS ===
{tools}
""".strip()

TRAJECTORY_INSTRUCTIONS = """
You evaluate the tool-call trajectory of a food security agent.

The agent has three tools:
- list_reports: discover available report filenames.
- search_reports: find relevant passages.
- get_report: fetch a full report by filename.

The happy path is: optional list_reports, one or two search_reports calls, then
get_report for the relevant reports. Two searches is acceptable, especially for
broad or multi-part questions. Missing list_reports is fine when the agent
searches directly.

Mark "bad" only when the trajectory is clearly wasteful:
- three or more searches,
- duplicate search queries,
- repeated get_report calls on the same file,
- no search before answering a question that needs evidence,
- or a long chain that adds nothing.

Mark "good" if the trajectory was reasonably efficient.
Give one concrete suggestion, or "none" if it was fine.
""".strip()

TRAJECTORY_PROMPT = """
User question:
{question}

Tool calls:
{tools}

Agent answer:
{agent_answer}
""".strip()


def create_correctness_judge() -> Agent:
    return Agent(
        name="correctness_judge",
        model=JUDGE_MODEL,
        instructions=CORRECTNESS_INSTRUCTIONS,
        output_type=CorrectnessResult,
    )


def create_instruction_judge() -> Agent:
    return Agent(
        name="instruction_judge",
        model=JUDGE_MODEL,
        instructions=INSTRUCTION_INSTRUCTIONS,
        output_type=InstructionFollowingResult,
    )


def create_trajectory_judge() -> Agent:
    return Agent(
        name="trajectory_judge",
        model=JUDGE_MODEL,
        instructions=TRAJECTORY_INSTRUCTIONS,
        output_type=TrajectoryResult,
    )


def _answer(entry: dict[str, Any]) -> str:
    response = entry.get("response")
    if isinstance(response, str):
        return response
    rag_response = entry.get("rag_response")
    if isinstance(rag_response, dict):
        return str(rag_response.get("answer", rag_response))
    return str(rag_response or response or "")


def _tools_text(entry: dict[str, Any]) -> str:
    tools = entry.get("tools") or []
    if not tools:
        return "(no tool calls)"
    return "\n".join(
        f"{i}. {tool.get('name')}({tool.get('args')})"
        for i, tool in enumerate(tools, 1)
    )


def format_correctness_prompt(entry: dict[str, Any]) -> str:
    return CORRECTNESS_PROMPT.format(
        question=entry["input"]["question"],
        reference_answer=entry["input"].get("reference_answer", ""),
        agent_answer=_answer(entry),
    )


def format_instruction_prompt(entry: dict[str, Any]) -> str:
    return INSTRUCTION_PROMPT.format(
        instructions=DEFAULT_INSTRUCTIONS,
        question=entry["input"]["question"],
        agent_answer=_answer(entry),
        tools=_tools_text(entry),
    )


def format_trajectory_prompt(entry: dict[str, Any]) -> str:
    return TRAJECTORY_PROMPT.format(
        question=entry["input"]["question"],
        tools=_tools_text(entry),
        agent_answer=_answer(entry),
    )
