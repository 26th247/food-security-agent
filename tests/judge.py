"""LLM judge for natural-language criteria on agent runs."""

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from tests.utils import collect_tools, get_model_name

judge_instructions = """
You are an expert judge evaluating a food security analyst agent.
Be strict: only mark a criterion as passed when there is clear evidence
in the agent output or tool calls.
""".strip()


class JudgeCriterion(BaseModel):
    """Evaluation of a single test requirement."""

    criterion_description: str = Field(
        description="The requirement the agent is being evaluated against."
    )
    passed: bool = Field(
        description="Whether the agent satisfied this requirement."
    )
    judgement: str = Field(
        description=(
            "Clear explanation with evidence from the agent output or tool calls."
        )
    )


class JudgeFeedback(BaseModel):
    """Full judge report across all criteria."""

    criteria: list[JudgeCriterion] = Field(
        description="One evaluation per provided criterion."
    )
    feedback: str = Field(
        description="Short overall summary of strengths and failures."
    )


judge_user_prompt_template = """
Evaluate the agent's performance based on the following criteria:
<CRITERIA>
{criteria}
</CRITERIA>

The agent's final output was:
<AGENT_OUTPUT>
{output}
</AGENT_OUTPUT>

Tool calls:
<TOOL_CALLS>
{tool_calls}
</TOOL_CALLS>
""".strip()


def create_judge_agent():
    return Agent(
        name="judge",
        model="openai:gpt-4o-mini",
        instructions=judge_instructions,
        output_type=JudgeFeedback,
    )


async def assert_criteria(result, criteria: list[str]):
    messages = result.new_messages()
    tool_calls = collect_tools(messages)
    output = str(result.output)

    judge_agent = create_judge_agent()
    judge_user_prompt = judge_user_prompt_template.format(
        criteria="\n".join(criteria),
        output=output,
        tool_calls="\n".join(str(tc) for tc in tool_calls),
    )

    judge_result = await judge_agent.run(judge_user_prompt)

    print("judge feedback:")
    print(judge_result.output.feedback)

    for criterion in judge_result.output.criteria:
        print(f"{criterion.criterion_description}: {criterion.judgement}")
        assert criterion.passed, (
            f"{criterion.criterion_description}: {criterion.judgement}"
        )
