"""Tests for converting Logfire OTel traces back into PydanticAI runs."""

import pytest

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.instrumented import InstrumentationSettings

from trace_replay import _trace_data_from_rows, fetch_trace, trace_to_run_result
from trace_replay.converter import otel_messages_to_pydantic


def sample_history():
    return [
        ModelRequest(parts=[SystemPromptPart("You are an analyst.")]),
        ModelRequest(parts=[UserPromptPart("What is driving food insecurity?")]),
        ModelResponse(
            parts=[
                TextPart("Let me search."),
                ToolCallPart(
                    "search_reports",
                    {"query": "Bay drought"},
                    tool_call_id="call_1",
                ),
            ],
            finish_reason="tool_call",
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    "search_reports",
                    [{"filename": "a.pdf", "content": "snippet"}],
                    tool_call_id="call_1",
                )
            ]
        ),
        ModelResponse(
            parts=[TextPart("Drought and conflict are named drivers.")],
            finish_reason="stop",
        ),
    ]


def test_round_trip_messages():
    original = sample_history()
    otel = InstrumentationSettings().messages_to_otel_messages(original)

    rebuilt = otel_messages_to_pydantic(otel)

    assert [m.kind for m in rebuilt] == [
        "request",
        "request",
        "response",
        "request",
        "response",
    ]

    assert isinstance(rebuilt[1].parts[0], UserPromptPart)
    assert rebuilt[1].parts[0].content == "What is driving food insecurity?"

    response = rebuilt[2]
    assert isinstance(response, ModelResponse)
    assert isinstance(response.parts[0], TextPart)
    tool_call = response.parts[1]
    assert isinstance(tool_call, ToolCallPart)
    assert tool_call.tool_name == "search_reports"
    assert tool_call.args == {"query": "Bay drought"}
    assert tool_call.tool_call_id == "call_1"

    tool_return = rebuilt[3].parts[0]
    assert isinstance(tool_return, ToolReturnPart)
    assert tool_return.tool_name == "search_reports"
    assert tool_return.content == [{"filename": "a.pdf", "content": "snippet"}]


def test_trace_to_run_result_text_output():
    otel = InstrumentationSettings().messages_to_otel_messages(sample_history())
    trace = _trace_data_from_rows(
        "a" * 32,
        [{"all_messages": otel, "input_tokens": "100", "output_tokens": 20}],
    )

    run = trace_to_run_result(trace)

    assert run.output == "Drought and conflict are named drivers."
    assert run.usage.input_tokens == 100
    assert run.usage.output_tokens == 20
    assert len(run.all_messages()) == 5


def test_trace_to_run_result_final_result():
    otel = [
        {
            "role": "user",
            "parts": [{"type": "text", "content": "q"}],
        },
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "final_result",
                    "arguments": {"answer": "A", "found_answer": True},
                }
            ],
        },
    ]
    trace = _trace_data_from_rows("b" * 32, [{"all_messages": otel}])

    run = trace_to_run_result(trace)

    assert run.output == {"answer": "A", "found_answer": True}


def test_merge_cumulative_snapshots_and_usage():
    first = [{"role": "user", "parts": [{"type": "text", "content": "q1"}]}]
    second = first + [
        {"role": "assistant", "parts": [{"type": "text", "content": "a1"}]}
    ]
    rows = [
        {"all_messages": first, "input_tokens": "10", "output_tokens": "5"},
        {"all_messages": second, "input_tokens": "20", "output_tokens": "7"},
    ]

    trace = _trace_data_from_rows("c" * 32, rows)

    assert len(trace.messages) == 2
    assert trace.input_tokens == 30
    assert trace.output_tokens == 12


def test_invalid_trace_id_rejected():
    with pytest.raises(ValueError):
        fetch_trace("not-a-trace-id", object())


class FakeClient:
    def __init__(self):
        self.sql = ""
        self.kwargs = {}

    def query_json_rows(self, sql, **kwargs):
        self.sql = sql
        self.kwargs = kwargs
        return {
            "rows": [
                {
                    "all_messages": [
                        {"role": "user", "parts": [{"type": "text", "content": "q"}]}
                    ],
                    "input_tokens": 3,
                    "output_tokens": 4,
                }
            ]
        }


def test_fetch_trace_filters_agent_and_passes_time_window():
    client = FakeClient()

    trace = fetch_trace("d" * 32, client, agent_name="food-security")

    assert "span_name = 'invoke_agent food-security'" in client.sql
    assert "gen_ai.aggregated_usage.input_tokens" in client.sql
    assert "gen_ai.usage.input_tokens" in client.sql
    assert client.kwargs["min_timestamp"] is not None
    assert trace.input_tokens == 3
    assert trace.output_tokens == 4


def test_invalid_agent_name_rejected():
    with pytest.raises(ValueError):
        fetch_trace("e" * 32, FakeClient(), agent_name="bad name")
