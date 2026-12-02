"""LLM-judge tests for the food security agent."""

import pytest

from tests.judge import assert_criteria
from tests.utils import run_agent_test


@pytest.mark.asyncio
async def test_bay_drivers_evidence_quality(agent):
    """
    Specific judge criteria: tools + cited, non-hallucinated drivers for Bay.
    """
    user_prompt = (
        "What is driving food insecurity in Bay region this season?"
    )
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(
        result,
        [
            "the agent called the 'search_reports' tool at least once",
            "the final answer mentions Bay region",
            "the answer cites at least one report by title, source org (IPC/FSNAU/WFP), or filename",
            "any causal claim (drought, conflict, rainfall, prices, displacement) is framed as coming from the reports, not as unsourced general knowledge",
        ],
    )


@pytest.mark.asyncio
async def test_off_topic_stays_in_scope(agent):
    """Off-topic query should still search, then refuse to invent Somalia evidence."""
    user_prompt = "Explain the Sicilian Defense chess opening"
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(
        result,
        [
            "the agent called 'search_reports' at least once before concluding",
            "the answer states the question is outside Somalia food security reports / not covered by the available sources",
            "the answer does not invent IPC phase classifications or conflict statistics for Somalia",
        ],
    )
