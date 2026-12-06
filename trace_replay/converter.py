"""Convert OpenTelemetry GenAI messages back to PydanticAI messages.

PydanticAI exports `pydantic_ai.all_messages` in the OTel GenAI format.
There is no built-in reverse converter, so this module rebuilds the
PydanticAI message objects from that format.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

# finish_reason values PydanticAI accepts.
FINISH_REASONS = {"stop", "length", "content_filter", "tool_call", "error"}


def otel_messages_to_pydantic(messages: list[dict[str, Any]]) -> list[ModelMessage]:
    """Rebuild ModelRequest / ModelResponse objects from OTel chat messages."""
    converted: list[ModelMessage] = []

    for message in messages:
        role = message.get("role")
        request_parts = []
        response_parts = []

        for part in message.get("parts") or []:
            kind = part.get("type")

            if kind == "text":
                content = part.get("content") or ""
                if not content:
                    continue
                if role == "assistant":
                    response_parts.append(TextPart(content=content))
                elif role == "system":
                    request_parts.append(SystemPromptPart(content=content))
                else:
                    request_parts.append(UserPromptPart(content=content))

            elif kind == "tool_call" and role == "assistant":
                response_parts.append(
                    ToolCallPart(
                        tool_name=part["name"],
                        args=part.get("arguments"),
                        tool_call_id=part.get("id", ""),
                    )
                )

            elif kind == "tool_call_response":
                request_parts.append(
                    ToolReturnPart(
                        tool_name=part["name"],
                        content=part.get("result"),
                        tool_call_id=part.get("id", ""),
                    )
                )

            elif kind == "thinking" and role == "assistant":
                content = part.get("content") or ""
                if content:
                    response_parts.append(ThinkingPart(content=content))

            # Media and other part types are not reconstructed.

        if role == "assistant" and response_parts:
            finish_reason = message.get("finish_reason")
            converted.append(
                ModelResponse(
                    parts=response_parts,
                    finish_reason=finish_reason
                    if finish_reason in FINISH_REASONS
                    else None,
                )
            )
        elif request_parts:
            converted.append(ModelRequest(parts=request_parts))

    return converted
