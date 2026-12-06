"""Streamlit chat UI for the food security analyst agent.

Run from the repo root:
    uv run streamlit run app.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import logfire
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent

from food_security_agent.agent import FoodSecurityAgentConfig, create_agent
from food_security_agent.tools import create_report_tools

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
MODEL = "openai:gpt-4o-mini"

st.set_page_config(
    page_title="Food Security Analyst",
    page_icon="🌾",
    layout="wide",
)

if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "No OPENAI_API_KEY found. Add it to .env in the repo root "
        "(OPENAI_API_KEY=sk-...) and rerun."
    )
    st.stop()


class ChatResponse(BaseModel):
    answer: str = Field(description="The final cited answer in markdown")
    followup_questions: list[str] = Field(
        description="Two or three follow-up questions an analyst could ask next"
    )


@st.cache_resource(show_spinner=False)
def setup_logfire():
    # if-token-present keeps local runs working without a Logfire account.
    logfire.configure(send_to_logfire="if-token-present")
    logfire.instrument_pydantic_ai()


@st.cache_resource(show_spinner=False)
def load_tools():
    return create_report_tools(DATA_DIR, use_cache=True)


def new_agent() -> Agent:
    # Fresh agent per run: its OpenAI client binds to this run's asyncio loop,
    # and asyncio.run closes that loop after every question.
    return create_agent(FoodSecurityAgentConfig(model=MODEL), load_tools())


setup_logfire()

with st.spinner("Loading report index…"):
    try:
        load_tools()
    except Exception as exc:
        st.error(f"Could not load the report index: {exc}")
        st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []
if "pending_followup" not in st.session_state:
    st.session_state.pending_followup = None
if "logfire_context" not in st.session_state:
    with logfire.span("streamlit_session"):
        st.session_state.logfire_context = logfire.get_context()


with st.sidebar:
    st.title("🌾 Food Security Analyst")
    st.caption("Somalia IPC / FSNAU / WFP reports")
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_messages = []
        st.session_state.pending_followup = None
        with logfire.span("streamlit_session"):
            st.session_state.logfire_context = logfire.get_context()
        st.rerun()


# ── History ──────────────────────────────────────────────────────────────────
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            f1, f2, _ = st.columns([1, 1, 8])
            if f1.button("👍", key=f"upvote_{idx}"):
                with logfire.attach_context(st.session_state.logfire_context):
                    logfire.info("user_feedback", feedback=1)
                st.toast("Thanks for the feedback!", icon="👍")
            if f2.button("👎", key=f"downvote_{idx}"):
                with logfire.attach_context(st.session_state.logfire_context):
                    logfire.info("user_feedback", feedback=-1)
                st.toast("Thanks for the feedback!", icon="👎")


# ── Follow-ups for latest assistant turn ─────────────────────────────────────
last_followups: list[str] = []
for msg in reversed(st.session_state.messages):
    if msg["role"] == "assistant" and msg.get("followup_questions"):
        last_followups = msg["followup_questions"]
        break

if last_followups and st.session_state.pending_followup is None:
    st.markdown("**Suggested follow-ups**")
    cols = st.columns(len(last_followups))
    for col, q in zip(cols, last_followups):
        if col.button(q, key=f"followup_{hash(q)}"):
            with logfire.attach_context(st.session_state.logfire_context):
                logfire.info("followup_question_clicked", question=q)
            st.session_state.pending_followup = q
            st.rerun()


user_input = st.chat_input("Ask about food security in Somalia…")

prompt = None
if user_input:
    prompt = user_input
    st.session_state.pending_followup = None
elif st.session_state.pending_followup:
    prompt = st.session_state.pending_followup
    st.session_state.pending_followup = None


if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Reading reports…"):
            try:
                with logfire.attach_context(st.session_state.logfire_context):
                    result = asyncio.run(
                        new_agent().run(
                            prompt,
                            message_history=st.session_state.agent_messages,
                            output_type=ChatResponse,
                        )
                    )
            except Exception as exc:
                st.error(f"Agent run failed: {exc}")
                st.stop()

        response: ChatResponse = result.output
        st.markdown(response.answer)

    st.session_state.agent_messages.extend(result.new_messages())
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "followup_questions": response.followup_questions,
        }
    )
    st.rerun()
