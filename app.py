"""Streamlit chat UI for the Somalia food security agent.

Run from the repo root:
    uv run streamlit run app.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.messages import FunctionToolCallEvent, TextPart

from food_security_agent.agent import FoodSecurityAgentConfig, create_agent
from food_security_agent.tools import create_report_tools

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="Food Security Assistant",
    page_icon="🌾",
    layout="wide",
)

st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stChatMessage"] {
    border-radius: 12px;
    margin-bottom: 0.5rem;
}
.activity-box {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    margin: 0.4rem 0 0.8rem 0;
    font-size: 0.82rem;
    color: #8b949e;
}
.activity-item { padding: 2px 0; }
</style>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []


@st.cache_resource(show_spinner=False)
def load_agent():
    tools = create_report_tools(DATA_DIR, use_cache=True)
    return create_agent(FoodSecurityAgentConfig(), tools)


with st.spinner("Loading report index…"):
    agent: Agent = load_agent()


with st.sidebar:
    st.title("🌾 Food Security")
    st.caption("Somalia IPC / FSNAU / WFP reports")
    st.divider()
    st.markdown(
        "Ask about region drivers, seasons, nutrition, or famine risk. "
        "Answers should stay grounded in the indexed reports."
    )
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_messages = []
        st.rerun()


def render_activities(activities: list[str], status: str) -> str:
    label = "⚙️ Agent activity - " + status
    lines = "\n".join(f'<div class="activity-item">{a}</div>' for a in activities)
    return f'<div class="activity-box"><strong>{label}</strong><br>{lines}</div>'


def activity_html_for_tool(tool_name: str, args) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"raw": args}
    args = args or {}

    if tool_name == "list_reports":
        return "📋 <em>List reports</em>"
    if tool_name == "search_reports":
        query = args.get("query", args)
        return f'🔍 <em>Search:</em> "{query}"'
    if tool_name == "get_report":
        filename = args.get("filename", args)
        return f"📄 <em>Get report:</em> {filename}"
    return f"⚙️ {tool_name}({str(args)[:80]})"


async def run_streaming(user_prompt: str, message_history: list, placeholders: list):
    """Run the agent: live tool activity + streamed final answer text."""
    text_ph = placeholders[0]
    act_ph = placeholders[1]
    act_list: list[str] = []
    answer_so_far = ""

    def _update_activities(status: str):
        act_ph.markdown(render_activities(act_list, status), unsafe_allow_html=True)

    _update_activities("Thinking…")

    async with agent.iter(
        user_prompt,
        message_history=message_history,
    ) as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node):
                async with node.stream(agent_run.ctx) as stream:
                    try:
                        async for text in stream.stream_text(delta=True):
                            answer_so_far += text
                            text_ph.markdown(answer_so_far + " ▌")
                    except Exception:
                        # Mid-run model turns may be tool-only; final text still lands in result.
                        async for response in stream.stream_response():
                            for part in response.parts:
                                if isinstance(part, TextPart) and part.content:
                                    answer_so_far += part.content
                                    text_ph.markdown(answer_so_far + " ▌")

            elif Agent.is_call_tools_node(node):
                async with node.stream(agent_run.ctx) as events:
                    async for event in events:
                        if not isinstance(event, FunctionToolCallEvent):
                            continue
                        tool_name = event.part.tool_name
                        if tool_name == "final_result":
                            continue
                        act_item = activity_html_for_tool(tool_name, event.part.args)
                        if act_item not in act_list:
                            act_list.append(act_item)
                            _update_activities("Thinking…")

        new_messages = agent_run.result.new_messages() if agent_run.result else []
        final = agent_run.result.output if agent_run.result else ""
        if final and not answer_so_far:
            answer_so_far = str(final)
            text_ph.markdown(answer_so_far)
        elif final and str(final) != answer_so_far:
            # Prefer full final output if streaming was partial
            answer_so_far = str(final)
            text_ph.markdown(answer_so_far)
        else:
            text_ph.markdown(answer_so_far)

    _update_activities("Done ✓")
    return answer_so_far, new_messages, act_list


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("activities"):
            st.markdown(
                render_activities(msg["activities"], "Done ✓"),
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])


prompt = st.chat_input("Ask about Somalia food security…")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        act_placeholder = st.empty()
        answer_placeholder = st.empty()

        answer, new_messages, act_list = asyncio.run(
            run_streaming(
                prompt,
                st.session_state.agent_messages,
                [answer_placeholder, act_placeholder],
            )
        )

    st.session_state.agent_messages.extend(new_messages)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "activities": act_list,
        }
    )
    st.rerun()
