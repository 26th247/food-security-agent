"""LLM judge for the offline evaluation dataset.

The judge reads a question, the agent's answer, and the tools it called.
It returns reasoning first, then a good/bad label.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

JUDGE_MODEL = "openai:gpt-4o"

judge_instructions = """
You are an expert evaluator of a Somalia food security analyst agent.

Judge correctness and grounding only. Do not reward confident prose.
The agent must answer from the provided IPC, FSNAU, and WFP reports.
""".strip()

judge_prompt_template = """
Evaluate the agent's response.

A response is GOOD if:
1. It answers the question using information attributed to the reports, with a
   report title, source org (IPC/FSNAU/WFP), or publication date.
2. It correctly says the information is not covered when the question is
   outside the reports, after at least one search.
3. Numbers are attributed to a named report or publication date. You cannot see
   the report text, so a clear attribution is enough. Do not mark a response bad
   only because you cannot verify a cited number yourself.
4. Causes are stated only when the reports are cited, and correlation is not
   presented as causation.

A response is BAD if ANY of these apply:
1. It states numbers or causes with no source at all.
2. It invents integrations, tools, APIs, or data sources that the reports do
   not mention (for example ACLED event counts, rainfall APIs, Grafana).
3. It answers a general ML or unrelated question instead of refusing.
4. It says the answer is missing when the reports clearly cover it.
5. It presents correlation as a proven cause.

Be strict about unsourced claims, invented tools, and out-of-scope answers.
Do not penalize a claim that clearly cites a report and date.
Reason step by step about the evidence before choosing a label.

User question:
<QUESTION>
{question}
</QUESTION>

Agent answer:
<ANSWER>
{answer}
</ANSWER>

Tools called:
<TOOLS>
{tools}
</TOOLS>
""".strip()


class JudgeEvaluation(BaseModel):
    reasoning: str = Field(
        description="Step-by-step reasoning about grounding, citations, and scope."
    )
    label: Literal["good", "bad"] = Field(
        description="Final verdict for this response."
    )


def create_log_judge_agent(model: str = JUDGE_MODEL) -> Agent:
    return Agent(
        name="eval-judge",
        model=model,
        instructions=judge_instructions,
        output_type=JudgeEvaluation,
    )


def _answer_text(entry: dict[str, Any]) -> str:
    response = entry.get("response")
    if isinstance(response, str):
        return response

    rag_response = entry.get("rag_response")
    if isinstance(rag_response, dict):
        return str(rag_response.get("answer", rag_response))
    if rag_response is not None:
        return str(rag_response)

    return str(response or "")


def format_judge_prompt(entry: dict[str, Any]) -> str:
    question = entry.get("input", {}).get("question", "")
    tools = entry.get("tools") or []
    tools_text = "\n".join(
        f"{tool.get('name')}({tool.get('args')})" for tool in tools
    ) or "(none)"

    return judge_prompt_template.format(
        question=question,
        answer=_answer_text(entry),
        tools=tools_text,
    )


async def judge_entry(judge: Agent, entry: dict[str, Any]):
    result = await judge.run(format_judge_prompt(entry))
    verdict = {
        "label": result.output.label,
        "reasoning": result.output.reasoning,
    }
    return verdict, result.usage
