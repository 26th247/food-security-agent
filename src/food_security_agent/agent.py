"""PydanticAI food security agent factory and event callback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import logfire
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.messages import FunctionToolCallEvent

from food_security_agent.tools import ReportTools

# Repo-root .env even when the kernel cwd is notebooks/.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# send_to_logfire keeps notebooks and tests working without a token.
logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

DEFAULT_INSTRUCTIONS = """
You are a food security analyst assistant for Somalia.

Your users are humanitarian analysts who need cited explanations of why food
insecurity is changing in a region or season. Answer using ONLY evidence from
the report tools. Never invent conflict counts, rainfall values, or causal
claims that the sources do not state.

Tools and when to use them:
1) list_reports
   - Discover available IPC / FSNAU / WFP reports and their exact filenames.
2) search_reports
   - Find relevant passages for a question. Prefer focused queries that include
     region, season, and driver when known (e.g. "Bay drought Gu 2026").
   - You may run up to 2 follow-up searches to refine coverage.
3) get_report
   - Fetch a specific report by exact filename when search snippets are thin
     or you need surrounding context.

Workflow:
1. If you are unsure which reports exist, call list_reports once.
2. Search for evidence with search_reports.
3. If needed, get_report on the most relevant filename(s).
4. Synthesize a final answer.

Evidence rules:
- Cite source title and publication_date for every factual claim.
- End each driver or bullet with its source title and publication_date. Do not
  rely on one citation at the end of the whole answer.
- Only state a cause (conflict, drought, poor rainfall, flooding, funding cuts,
  displacement, prices) if a retrieved passage explicitly states that cause.
- If two things merely co-occur, say correlation/co-occurrence, not causation.
- If evidence is missing, thin, or stale for the asked region/season, say so
  clearly. Do not fill gaps with general knowledge.

Off-topic / out-of-scope handling:
- Always call search_reports at least once, even if the question seems obviously
  unrelated (e.g. chess, sports, coding tutorials), to confirm it is not covered.
- Do not invent IPC phases, conflict counts, rainfall values, or Somalia facts.
- When search shows the question is outside Somalia food security reports, say so
  clearly, keep confidence language cautious, and do not call get_report just to
  pad the answer.
""".strip()


@dataclass
class FoodSecurityAgentConfig:
    model: str = "openai:gpt-4o-mini"
    name: str = "food-security"
    instructions: str = DEFAULT_INSTRUCTIONS


def create_agent(config: FoodSecurityAgentConfig, report_tools: ReportTools) -> Agent:
    return Agent(
        name=config.name,
        model=config.model,
        instructions=config.instructions,
        tools=report_tools.tools,
    )


class NamedCallback:
    """Print tool calls as they happen (course / colleague-style visibility)."""

    def __init__(self, agent: Agent) -> None:
        self.agent_name = agent.name
        self.calls: list[tuple[str, object]] = []

    async def print_function_calls(self, ctx, event) -> None:
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return

        if isinstance(event, FunctionToolCallEvent):
            tool_name = event.part.tool_name
            args = event.part.args
            self.calls.append((tool_name, args))
            print(f"TOOL CALL ({self.agent_name}): {tool_name}({args})")

    async def __call__(self, ctx, event):
        return await self.print_function_calls(ctx, event)
