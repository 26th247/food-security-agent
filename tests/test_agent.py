"""Tests for the food security agent."""

import pytest

from tests.utils import collect_tools, run_agent_test

QUESTION = "What is driving food insecurity in Bay region this season?"


@pytest.mark.asyncio
async def test_agent_runs(agent):
    """Run the agent and check it returns a cited answer."""
    result = await run_agent_test(agent, QUESTION)

    assert isinstance(result.output, str)
    assert len(result.output) > 200
    assert (result.usage.input_tokens or 0) > 0
    assert (result.usage.output_tokens or 0) > 0


@pytest.mark.asyncio
async def test_agent_uses_tools(agent):
    """Check that the agent searches reports with the wired tools."""
    result = await run_agent_test(agent, QUESTION)

    tool_calls = collect_tools(result.new_messages())

    assert tool_calls
    assert tool_calls[0].name == "search_reports"
    assert {tc.name for tc in tool_calls} <= {
        "search_reports",
        "get_report",
        "list_reports",
    }


@pytest.mark.asyncio
async def test_agent_cites_a_source(agent):
    """The answer must name at least one of the report sources."""
    result = await run_agent_test(agent, QUESTION)

    answer = result.output
    assert any(source in answer for source in ("IPC", "FSNAU", "WFP"))
