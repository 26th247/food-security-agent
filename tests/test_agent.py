"""Hard assertion tests for the food security agent."""

import pytest

from tests.utils import collect_tools, run_agent_test


@pytest.mark.asyncio
async def test_agent_searches_for_bay_drivers(agent):
    """
    Happy-path tool + response check.

    Analysts asking about Bay drivers should trigger search_reports (and often
    get_report). The answer should mention Bay and stay grounded in reports.
    """
    user_prompt = (
        "What is driving food insecurity in Bay region this season?"
    )
    result = await run_agent_test(agent, user_prompt)

    tool_calls = collect_tools(result.new_messages())
    tool_names = [tc.name for tc in tool_calls]

    assert len(tool_calls) >= 1
    assert "search_reports" in tool_names

    # First real research step should be a search (list_reports may come first).
    first_research = next(
        name for name in tool_names if name in {"search_reports", "get_report"}
    )
    assert first_research == "search_reports"

    answer = str(result.output).lower()
    assert "bay" in answer
    assert result.output is not None
