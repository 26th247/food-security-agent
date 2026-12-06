# food-security-agent

A food security analyst assistant that helps analysts understand why food insecurity is changing in a region, built for the AI Engineering Buildcamp capstone.

## The Problem

Humanitarian analysts, researchers, and development practitioners need to explain why food insecurity is changing in a region. Today that means reading through multiple situation reports, separately checking conflict event data and rainfall trends, and piecing the picture together by hand. It's slow, and it's easy to miss a source or overstate a link between unrelated signals.

## What It Does

An analyst asks a question like "What is driving food insecurity in Bay region this season, and have conflict events or rainfall changed there?" The system retrieves relevant passages from food security reports, calls tools to pull recent conflict events and rainfall anomalies for that region and period, and returns a cited answer.

It separates what the sources state from what the data merely correlates with, and says clearly when evidence is thin, stale, or missing. It will never present a causal claim the data can't support.

The first version is built and tested on Somalia, chosen for its rich public data on both conflict and climate, but country is a parameter in the retrieval and tools, so the same system can be adapted to other countries by pointing it at different reports and regions.

## Setup

1. Install uv if you don't have it yet: https://docs.astral.sh/uv/getting-started/installation/

2. Clone this repository (or download the zip and extract it).

3. Create a `.env` file from the template and add your API key (and your Logfire tokens for monitoring and trace replay):

       cp .env.example .env

4. Install dependencies:

       uv sync

5. Start Jupyter:

       uv run jupyter notebook

## Chat app

Streamlit UI over the same agent:

```bash
uv run streamlit run app.py
```

Each chat is one Logfire trace (`streamlit_session`). Follow-up clicks and thumbs up/down are events inside that trace. Needs `OPENAI_API_KEY`, and `LOGFIRE_TOKEN` for the dashboard.

## Tests

The suite makes real OpenAI calls.

```bash
uv sync --group dev
uv run pytest
# judge tests in parallel
uv run pytest tests/test_judge.py -n 4 -s
```

- `tests/test_agent.py` - smoke run, tool order, source citations
- `tests/test_judge.py` - LLM judges for citations, causal discipline, off-topic handling
- `tests/cost_tracker.py` - token usage and estimated cost after each session
- `tests/judge_scenarios.md` - scenarios and criteria notes

## Trace replay

`trace_replay/` downloads agent traces from Logfire and rebuilds PydanticAI `AgentRunResult` objects for evaluation. Add `LOGFIRE_READ_TOKEN` to `.env` (project settings -> Read tokens), then run `notebooks/05-trace-replay.ipynb`. It saves `data/logs.bin`, which is gitignored.

## Notebooks

- `notebooks/01-setup.ipynb` - smoke test that confirms your environment works
- `notebooks/02-rag.ipynb` - week-1 RAG baseline (`search` → `build_prompt` → `llm` → `rag`)
- `notebooks/03-agents.ipynb` - week-3 tool-calling agent over the same reports
- `notebooks/04-monitoring.ipynb` - week-5 Logfire trace for a two-turn session
- `notebooks/05-trace-replay.ipynb` - week-5 download traces and rebuild agent runs for evaluation

## Package layout

- `src/food_security_agent/tools.py` - `ReportTools` (`list_reports`, `search_reports`, `get_report`)
- `src/food_security_agent/agent.py` - PydanticAI agent factory, tool-call callback, Logfire setup
- `app.py` - Streamlit chat UI with session tracing and feedback events
- `trace_replay/` - download Logfire traces and rebuild PydanticAI agent runs
- `tests/` - pytest suite (agent checks + LLM judges + trace replay)
- `homework/week3-agents/answers.md` - homework Q1–Q3 notes for submission
- `homework/week4-testing/answers.md` - week-4 testing homework (scenarios + criteria)

## Data

Put your project data in the `data/` folder. See `notebooks/02-rag.ipynb` for how to load it.
