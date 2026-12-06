"""Helpers for inspecting agent runs in tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tests.cost_tracker import capture_usage


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


def collect_tools(messages) -> list[ToolCall]:
    """Collect real tool calls from result.new_messages(), skipping final_result."""
    tool_calls: list[ToolCall] = []

    for m in messages:
        for p in m.parts:
            if p.part_kind != "tool-call":
                continue
            if p.tool_name == "final_result":
                continue
            tool_calls.append(ToolCall(p.tool_name, p.args))

    return tool_calls


def get_model_name(agent):
    provider = agent.model.system
    model_name = agent.model.model_name
    return f"{provider}:{model_name}"


async def run_agent_test(agent, user_prompt, message_history=None):
    """Run the agent and capture usage for cost tracking."""
    result = await agent.run(user_prompt, message_history=message_history)
    capture_usage(get_model_name(agent), result)
    return result
