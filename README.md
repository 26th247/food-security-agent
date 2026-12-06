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

## Evaluations

Offline evaluation set, human labels, and an aligned judge.

```bash
# 1. run the agent on all 27 questions
uv run python evals/run_agent_evals.py

# 2. label the runs by hand
uv run streamlit run evals/label_evals.py

# 3. align the judge with your labels
uv run python evals/evaluate_judge.py --data evals/evals_run_<date>_results.json

# 4. full quality report
uv run python evals/run_evals.py
```

- `evals/questions.csv` - 27 scenarios across content groups and phrasing types
- `evals/run_agent_evals.py` - batch agent runs, saved to `evals/evals_run_<date>.json`
- `evals/label_evals.py` - Streamlit labeling app, saves `<date>_results.json`
- `evals/llm_judge.py` - judge prompt and structured output
- `evals/evaluate_judge.py` - agreement, precision, recall, confusion matrix
- `evals/run_evals.py` - agent plus judge, percentage good, cost and time

A generated dataset is in `evals/evals_run_2026-12-06.json`.

### Synthetic questions

Generated from 121 usable report pages, 177 questions with reference answers.

```bash
# generate questions and reference answers
uv run python evals/generate_synthetic.py

# run the agent on every generated question
uv run python evals/run_evals_synthetic.py

# three judges: correctness, instruction following, trajectory
uv run python evals/run_judges_synthetic.py --data evals/evals_run_2026-12-06_synthetic.json

# explore good and bad cases
uv run streamlit run evals/explore_synthetic.py
```

- `evals/synthetic.py` - PDF page loading, generator prompt, structured output, parallel map
- `evals/generate_synthetic.py` - writes `evals/questions_generated.csv`
- `evals/run_evals_synthetic.py` - parallel agent runs, saves `_synthetic.json`
- `evals/synthetic_judges.py` - correctness, instruction, and trajectory judges
- `evals/run_judges_synthetic.py` - saves `_synthetic_judged.json`
- `evals/explore_synthetic.py` - Streamlit explorer with judge filters

Current counts: correctness 128 good / 49 bad, instruction 156 / 21, trajectory 170 / 7. These judges are exploratory and not aligned with human labels yet.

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
- `evals/` - offline evaluation questions, labeling app, judge, and report
- `tests/` - pytest suite (agent checks + LLM judges + trace replay)
- `homework/week3-agents/answers.md` - homework Q1–Q3 notes for submission
- `homework/week4-testing/answers.md` - week-4 testing homework (scenarios + criteria)

## Data

Put your project data in the `data/` folder. See `notebooks/02-rag.ipynb` for how to load it.
