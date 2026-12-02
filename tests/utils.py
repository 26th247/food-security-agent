"""Helpers for agent pytest runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from food_security_agent.agent import NamedCallback


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


def collect_tools(messages) -> list[ToolCall]:
    """Collect real tool calls from result.new_messages(), skip final_result."""
    tool_calls: list[ToolCall] = []

    for m in messages:
        for p in m.parts:
            if getattr(p, "part_kind", None) != "tool-call":
                continue
            if p.tool_name == "final_result":
                continue
            tool_calls.append(ToolCall(p.tool_name, p.args))

    return tool_calls


def get_model_name(agent) -> str:
    return f"{agent.model.system}:{agent.model.model_name}"


async def run_agent_test(agent, user_prompt: str, message_history=None):
    """Run the agent quietly enough for tests; still capture tool calls on the callback."""
    if message_history is None:
        message_history = []

    callback = NamedCallback(agent)
    result = await agent.run(
        user_prompt,
        event_stream_handler=callback,
        message_history=message_history,
    )
    return result
