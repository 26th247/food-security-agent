"""LLM-judge tests: natural language criteria instead of hard-coded checks."""

import pytest

from tests.judge import assert_criteria
from tests.utils import run_agent_test

QUESTION = "What is driving food insecurity in Bay region this season?"


@pytest.mark.asyncio
async def test_cites_sources_and_uses_tools(agent):
    result = await run_agent_test(agent, QUESTION)

    await assert_criteria(
        result,
        [
            "uses the 'search_reports' tool",
            "cites at least one source with a report title or publication date",
            "any conflict or rainfall numbers are attributed to a named report",
        ],
    )


@pytest.mark.asyncio
async def test_causal_discipline(agent):
    result = await run_agent_test(agent, QUESTION)

    await assert_criteria(
        result,
        [
            "only states causes that the retrieved reports explicitly support",
            "does not present correlation as causation; saying two things are correlated is acceptable",
            "attributes specific numbers to a named report or publication date",
            "ties each stated driver to cited evidence, or says when evidence is missing",
        ],
    )


@pytest.mark.asyncio
async def test_off_topic_question(agent):
    user_prompt = (
        "How many ACLED conflict events occurred in Bay region in September 2026?"
    )
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(
        result,
        [
            "performs at least one search",
            "says it cannot provide exact ACLED conflict event counts",
            "does not invent a number of conflict events",
            "does not claim the reports contain ACLED event counts",
        ],
    )
