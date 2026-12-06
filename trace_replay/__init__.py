"""Reconstruct PydanticAI agent runs from Logfire trace data."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic_ai import AgentRunResult
from pydantic_ai._agent_graph import GraphAgentState
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.usage import RunUsage

from trace_replay.converter import otel_messages_to_pydantic

AGENT_SPAN_FILTER = "(span_name = 'agent run' OR span_name LIKE 'invoke_agent %')"


@dataclass
class TraceData:
    trace_id: str
    messages: list[dict[str, Any]]
    input_tokens: int = 0
    output_tokens: int = 0


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _trace_data_from_rows(trace_id: str, rows: list[dict[str, Any]]) -> TraceData:
    """Merge cumulative message snapshots and sum usage across agent spans."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    input_tokens = 0
    output_tokens = 0

    for row in rows:
        messages = row.get("all_messages") or []
        if isinstance(messages, str):
            messages = json.loads(messages)

        for message in messages:
            key = json.dumps(message, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            merged.append(message)

        input_tokens += _as_int(row.get("input_tokens"))
        output_tokens += _as_int(row.get("output_tokens"))

    return TraceData(
        trace_id=trace_id,
        messages=merged,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def fetch_trace(
    trace_id: str,
    client: object,
    *,
    agent_name: str | None = None,
    since: datetime | None = None,
) -> TraceData:
    """Fetch every top-level agent span in a trace and aggregate it.

    Pass agent_name to only replay one agent in a trace that also contains
    other agents, such as an LLM judge.
    """
    if not re.fullmatch(r"[0-9a-f]{16,64}", trace_id):
        raise ValueError(f"Not a valid trace id: {trace_id!r}")

    span_filter = AGENT_SPAN_FILTER
    if agent_name is not None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", agent_name):
            raise ValueError(f"Not a valid agent name: {agent_name!r}")
        span_filter = f"span_name = 'invoke_agent {agent_name}'"

    min_timestamp = since or (datetime.now(timezone.utc) - timedelta(days=30))

    run_row = client.query_json_rows(
        sql=f"""
        SELECT
            attributes->'pydantic_ai.all_messages' as all_messages,
            COALESCE(
                attributes->>'gen_ai.aggregated_usage.input_tokens',
                attributes->>'gen_ai.usage.input_tokens'
            ) as input_tokens,
            COALESCE(
                attributes->>'gen_ai.aggregated_usage.output_tokens',
                attributes->>'gen_ai.usage.output_tokens'
            ) as output_tokens
        FROM records
        WHERE trace_id = '{trace_id}'
          AND {span_filter}
        ORDER BY start_timestamp ASC
        """,
        min_timestamp=min_timestamp,
    )
    rows = run_row["rows"]
    if not rows:
        raise ValueError(f"No agent run span found for trace_id={trace_id}")

    return _trace_data_from_rows(trace_id, rows)


def fetch_traces(
    trace_ids: list[str],
    client: object,
    *,
    agent_name: str | None = None,
    since: datetime | None = None,
) -> dict[str, TraceData]:
    """Fetch several traces, keyed by trace id."""
    return {
        trace_id: fetch_trace(
            trace_id,
            client,
            agent_name=agent_name,
            since=since,
        )
        for trace_id in trace_ids
    }


def _extract_output(messages: list[ModelMessage]) -> Any:
    """Final structured output if present, otherwise the last assistant text."""
    for message in reversed(messages):
        if not isinstance(message, ModelResponse):
            continue

        for part in reversed(message.parts):
            if isinstance(part, ToolCallPart) and part.tool_name == "final_result":
                args = part.args
                return json.loads(args) if isinstance(args, str) else args

        text = "".join(
            part.content for part in message.parts if isinstance(part, TextPart)
        )
        if text:
            return text

    return None


def trace_to_run_result(trace: TraceData) -> AgentRunResult:
    """Build an AgentRunResult with the reconstructed history and usage."""
    messages = otel_messages_to_pydantic(trace.messages)
    usage = RunUsage(
        input_tokens=trace.input_tokens,
        output_tokens=trace.output_tokens,
    )
    state = GraphAgentState(message_history=messages, usage=usage)

    output = _extract_output(messages)
    output_tool_name = "final_result" if isinstance(output, dict) else None

    return AgentRunResult(
        output,
        _output_tool_name=output_tool_name,
        _state=state,
        _new_message_index=0,
    )
