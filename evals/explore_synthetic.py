"""Explore synthetic evaluation results with judge filters.

Run from the repo root:
    uv run streamlit run evals/explore_synthetic.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.pipeline import EVALS_DIR  # noqa: E402

st.set_page_config(
    page_title="Explore synthetic evals",
    page_icon="🔎",
    layout="wide",
)

JUDGES = {
    "correctness": "judge_answer_correctness",
    "instruction": "judge_instruction_following",
    "trajectory": "judge_trajectory",
}


def find_files() -> list[Path]:
    return sorted(EVALS_DIR.glob("*_synthetic_judged.json"))


def answer_text(entry: dict) -> str:
    response = entry.get("response")
    if isinstance(response, str):
        return response
    rag_response = entry.get("rag_response")
    if isinstance(rag_response, dict):
        return str(rag_response.get("answer", rag_response))
    return str(rag_response or response or "")


files = find_files()
if not files:
    st.error(
        "No synthetic judged files found. Run:\n\n"
        "uv run python evals/generate_synthetic.py\n"
        "uv run python evals/run_evals_synthetic.py\n"
        "uv run python evals/run_judges_synthetic.py --data <synthetic file>"
    )
    st.stop()

source = st.sidebar.selectbox("Judged file", files, format_func=lambda p: p.name)
with source.open(encoding="utf-8") as f:
    entries = json.load(f)

filters = {}
for label, key in JUDGES.items():
    filters[key] = st.sidebar.selectbox(
        label.capitalize(),
        ["all", "good", "bad"],
    )

search = st.sidebar.text_input("Search question")

filtered = []
for entry in entries:
    question = entry.get("input", {}).get("question", "")
    if search and search.lower() not in question.lower():
        continue
    if any(
        value != "all" and entry.get(key, {}).get("score") != value
        for key, value in filters.items()
    ):
        continue
    filtered.append(entry)

st.sidebar.caption(f"{len(filtered)}/{len(entries)} items")

if not filtered:
    st.info("No items match these filters.")
    st.stop()

signature = f"{source}|{filters}|{search}"
if st.session_state.get("signature") != signature:
    st.session_state.signature = signature
    st.session_state.index = 0

index = min(st.session_state.get("index", 0), len(filtered) - 1)
entry = filtered[index]
question = entry.get("input", {}).get("question", "")
row = entry.get("input", {})

st.title("Synthetic evaluation results")
st.caption(
    f"{source.name} | item {index + 1}/{len(filtered)} | "
    f"{row.get('filename', '')} page {row.get('page_number', '')} | "
    f"{row.get('question_type', '')}"
)
st.subheader(question)

st.markdown("**Reference answer**")
st.markdown(row.get("reference_answer", "(none)"))

st.markdown("**Agent answer**")
st.markdown(answer_text(entry))

with st.expander("Tool calls"):
    st.json(entry.get("tools") or [])

for label, key in JUDGES.items():
    judge = entry.get(key, {})
    score = judge.get("score", "?")
    with st.expander(f"{label.capitalize()}: {score}", expanded=score == "bad"):
        st.markdown(judge.get("reasoning", "(no reasoning)"))
        if judge.get("suggestion"):
            st.markdown(f"**Suggestion:** {judge['suggestion']}")

col_prev, col_next = st.columns(2)
with col_prev:
    if st.button("Previous", use_container_width=True):
        st.session_state.index = max(index - 1, 0)
        st.rerun()
with col_next:
    if st.button("Next", use_container_width=True):
        st.session_state.index = min(index + 1, len(filtered) - 1)
        st.rerun()
