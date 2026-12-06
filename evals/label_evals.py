"""Streamlit app for human labeling of evaluation runs.

Run from the repo root:
    uv run streamlit run evals/label_evals.py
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
    page_title="Label evaluation runs",
    page_icon="🏷️",
    layout="wide",
)


def find_results_files() -> list[Path]:
    return sorted(
        path
        for path in EVALS_DIR.glob("evals_run_*.json")
        if not path.stem.endswith("_results")
    )


def results_path(source: Path) -> Path:
    return source.with_name(f"{source.stem}_results.json")


def load_data(source: Path) -> list[dict]:
    labeled = results_path(source)
    path = labeled if labeled.exists() else source
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_data(source: Path, data: list[dict]) -> Path:
    path = results_path(source)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def answer_text(entry: dict) -> str:
    response = entry.get("response")
    if isinstance(response, str):
        return response
    rag_response = entry.get("rag_response")
    if isinstance(rag_response, dict):
        return str(rag_response.get("answer", rag_response))
    return str(rag_response or response or "")


files = find_results_files()
if not files:
    st.error(
        "No evals_run_*.json files found. Generate them first:\n\n"
        "uv run python evals/run_agent_evals.py"
    )
    st.stop()

source = st.sidebar.selectbox(
    "Results file",
    files,
    format_func=lambda path: path.name,
)
data = load_data(source)

if st.session_state.get("file") != str(source):
    st.session_state.file = str(source)
    st.session_state.index = next(
        (i for i, entry in enumerate(data) if entry.get("label") not in {"good", "bad"}),
        0,
    )

total = len(data)
labeled = sum(entry.get("label") in {"good", "bad"} for entry in data)
st.sidebar.progress(labeled / total if total else 0.0)
st.sidebar.caption(f"{labeled}/{total} labeled")

index = min(st.session_state.get("index", 0), total - 1)
entry = data[index]
question = entry.get("input", {}).get("question", "")
group = entry.get("input", {}).get("group", "")
kind = entry.get("input", {}).get("type", "")

st.title("Label evaluation runs")
st.caption(f"{source.name} | item {index + 1}/{total} | {group} | {kind}")
st.subheader(question)
st.markdown(answer_text(entry))

with st.expander("Tool calls"):
    st.json(entry.get("tools") or [])

current = entry.get("label")
label = st.radio(
    "Is this response good?",
    ["good", "bad"],
    index=1 if current == "bad" else 0,
    horizontal=True,
    key=f"label_{index}",
)
comments = st.text_area(
    "Comments",
    value=entry.get("comments", ""),
    key=f"comments_{index}",
    placeholder="What is good or bad about this response?",
)

col_save, col_prev, col_next = st.columns([2, 1, 1])

with col_save:
    if st.button("Save and next", type="primary", use_container_width=True):
        entry["label"] = label
        entry["comments"] = comments
        save_data(source, data)

        next_index = next(
            (
                i
                for i in range(index + 1, total)
                if data[i].get("label") not in {"good", "bad"}
            ),
            None,
        )
        if next_index is None:
            next_index = next(
                (
                    i
                    for i in range(total)
                    if data[i].get("label") not in {"good", "bad"}
                ),
                index,
            )
        st.session_state.index = next_index
        st.rerun()

with col_prev:
    if st.button("Previous", use_container_width=True):
        st.session_state.index = max(index - 1, 0)
        st.rerun()

with col_next:
    if st.button("Next", use_container_width=True):
        st.session_state.index = min(index + 1, total - 1)
        st.rerun()

if labeled == total:
    st.success("All items labeled. Run the judge alignment next.")
    st.code(
        f"uv run python evals/evaluate_judge.py --data {results_path(source)}",
        language="bash",
    )
