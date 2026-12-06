# food-security-agent

A report-grounded food security analyst assistant for Somalia, built for the AI Engineering Buildcamp capstone.

## The Problem

Humanitarian analysts, researchers, and development practitioners need to explain why food insecurity is changing in a region. Today that means reading through multiple situation reports, piecing the evidence together by hand, and trying to separate what the sources actually say from what only looks correlated. It is slow, it is easy to miss a source, and it is easy to overstate a link.

## What It Does

An analyst asks a question like "What is driving food insecurity in Bay region this season?" The assistant retrieves relevant passages from a curated set of IPC, FSNAU, and WFP reports and returns an answer with the source title and publication date.

The agent has three tools:

- `list_reports` - discover the reports in the knowledge base, with source and date.
- `search_reports` - search report text and return ranked passages.
- `get_report` - fetch a full report by filename when snippets are not enough.

It refuses questions the reports do not cover, avoids inventing numbers, and separates causal claims from co-occurrence. It is built for Somalia. Adapting it to another country means replacing `data/` and the region list in `src/food_security_agent/tools.py`.

This version is a report-grounded research assistant. It does not call live conflict, rainfall, or market-price APIs.

## Data coverage

The knowledge base is 8 official PDF reports published between 2025 and 2026. The latest is 23 September 2026.

| Report | Organisation | Published |
| --- | --- | --- |
| `ipc_somalia_post_deyr_2025_findings_feb2026.pdf` | IPC / FSNAU | 2026-02-24 (see note in sources) |
| `ipc_somalia_apr_jun2025_report.pdf` | IPC | 2025-03-29 |
| `ipc_somalia_jul_dec2026_report.pdf` | IPC | 2026-09-23 |
| `ipc_somalia_jul_dec2026_snapshot.pdf` | IPC | 2026-09-23 |
| `fsnau_post_gu_2026_nutrition_summary.pdf` | FSNAU | 2026-09-23 |
| `fsnau_cfsva_2026.pdf` | SNBS / FSNAU / WFP | 2026 |
| `wfp_somalia_country_brief_feb2026.pdf` | WFP | 2026-02 |
| `wfp_somalia_country_brief_nov2025.pdf` | WFP | 2025-11 |

Coverage is national plus regional breakdowns, including Bay, with nutrition indicators and IPC phase analysis. Full titles, URLs, and collection notes are in [`data/SOURCES.md`](data/SOURCES.md).

The corpus is a snapshot. If you ask about events after September 2026, the assistant should say the reports do not cover them. That is intentional, not a bug.

## What this is not

- **Not a live early-warning system.** No ACLED conflict events, rainfall feeds, or market prices in this version.
- **Not a farmer-facing tool.** The interface is English, report-based, and aimed at analysts. Farmers would need Somali language, voice or SMS, local prices, and actionable advisories.
- **Not page-level citation yet.** Answers cite report title, source, and publication date, not a page number.
- **Not a production deployment.** There is no authentication, audit trail, or access control in the Streamlit app.

## Setup

1. Install uv if you do not have it: https://docs.astral.sh/uv/getting-started/installation/

2. Clone the repository.

3. Create a `.env` from the template:

       cp .env.example .env

   Set the keys you need:

       OPENAI_API_KEY=sk-...
       LOGFIRE_TOKEN=pylf_v1_...        # optional, sends traces to Logfire
       LOGFIRE_READ_TOKEN=pylf_v1_...   # optional, queries traces for replay

4. Install dependencies, including the dev tools:

       uv sync --group dev

5. Start Jupyter if you want the notebooks:

       uv run jupyter notebook

6. Start the chat app:

       uv run streamlit run app.py --server.address 127.0.0.1

   Open http://localhost:8501.

## Chat app

The Streamlit UI runs the same agent as the notebooks and tests.

```bash
uv run streamlit run app.py --server.address 127.0.0.1
```

Each chat is one Logfire trace (`streamlit_session`). Follow-up clicks and thumbs up/down are events inside that trace. Needs `OPENAI_API_KEY`, and `LOGFIRE_TOKEN` for the dashboard.

The app builds the report index once, caches it, and creates a fresh agent per question so the OpenAI client stays on the current asyncio loop. Clear conversation starts a new trace.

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
- `tests/test_evals.py` - offline checks for evaluation metrics and prompts
- `tests/test_retrieval.py` - offline checks for retrieval metrics
- `tests/test_synthetic.py` - offline checks for synthetic generation and judges
- `tests/test_trace_replay.py` - OTel to PydanticAI round trip, snapshot merging, token summing
- `tests/cost_tracker.py` - token usage and estimated cost after each session
- `tests/judge_scenarios.md` - scenarios and criteria notes

For a free offline run:

```bash
uv run pytest tests/test_evals.py tests/test_trace_replay.py tests/test_synthetic.py -q
```

## Trace replay

`trace_replay/` downloads agent traces from Logfire and rebuilds PydanticAI `AgentRunResult` objects for evaluation. Add `LOGFIRE_READ_TOKEN` to `.env` (project settings -> Read tokens), then run `notebooks/05-trace-replay.ipynb`. It saves `data/logs.bin`, which is gitignored.

The replay handles grouped session traces, cumulative message snapshots, aggregated token usage, and agent filters when a test trace also contains an LLM judge.

## Retrieval evaluation

The knowledge base uses minsearch over the report text. Chunk size was chosen by evaluation, not by guesswork.

`evals/retrieval_questions.csv` has 24 questions. Each row lists the relevant report filenames and a phrase the retrieved chunk must contain. Two metrics are reported:

- Report hit@5: did the top 5 include a relevant report?
- Evidence hit@5 and MRR: did a relevant chunk actually contain the answer phrase, and at what rank?

```bash
uv run python evals/evaluate_retrieval.py
```

| Chunk size / overlap | Chunks | Report hit@5 | Evidence hit@5 | Evidence MRR |
| --- | ---: | ---: | ---: | ---: |
| 1000 / 500 | 766 | 1.00 | 0.96 | 0.74 |
| 1500 / 750 | 509 | 1.00 | 1.00 | 0.82 |
| 3000 / 1500 | 253 | 1.00 | 1.00 | 0.90 |

Report-level retrieval was saturated for every config, so evidence-level retrieval decided it. The project uses **3000 characters with 1500 overlap**, set in `src/food_security_agent/tools.py`. The cache file is versioned by chunk size so an old index is never reused.

The 24 questions and per-question results are in `evals/retrieval_questions.csv`, `evals/retrieval_results.csv`, and `evals/retrieval_results_summary.csv`.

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

Manual evaluation status:

- 27/27 questions labeled by hand.
- Judge agreement: 78% accuracy, 67% recall and 29% precision on the bad class. There are only 3 human-bad cases, so precision is noisy.
- Labels: `evals/evals_run_2026-12-06_results.json`.
- Judge comparison: `evals/evals_run_2026-12-06_results_judged.csv`.
- These runs were made before the 3000/1500 retrieval change. Rerun for a like-for-like comparison.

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

Current counts: correctness 128 good / 49 bad, instruction 156 / 21, trajectory 170 / 7. These judges are exploratory and not aligned with human labels yet. The counts were measured with the earlier 1500/750 index; rerun after the 3000/1500 retrieval change for a like-for-like comparison.

## Makefile

Common commands are wrapped in the Makefile:

```bash
make install        # uv sync --group dev
make test           # full pytest suite (paid API calls)
make test-offline   # offline tests only
make retrieval      # retrieval evaluation (chunk sizes)
make app            # Streamlit app on localhost
make label          # labeling app
make evals          # run the 27 manual questions
make evals-judge    # align the judge (DATA=... to override)
make quality        # full quality report
make synthetic      # generate and run synthetic questions
make synthetic-judge
make explore
```

## Notebooks

- `notebooks/01-setup.ipynb` - smoke test that confirms your environment works
- `notebooks/02-rag.ipynb` - week-1 RAG baseline (`search` -> `build_prompt` -> `llm` -> `rag`)
- `notebooks/03-agents.ipynb` - week-3 tool-calling agent over the same reports
- `notebooks/04-monitoring.ipynb` - week-5 Logfire trace for a two-turn session
- `notebooks/05-trace-replay.ipynb` - week-5 download traces and rebuild agent runs for evaluation

## Package layout

- `src/food_security_agent/tools.py` - `ReportTools` (`list_reports`, `search_reports`, `get_report`)
- `src/food_security_agent/agent.py` - PydanticAI agent factory, tool-call callback, Logfire setup
- `app.py` - Streamlit chat UI with session tracing and feedback events
- `trace_replay/` - download Logfire traces and rebuild PydanticAI agent runs
- `evals/` - evaluation questions, labeling app, judges, synthetic data, quality report
- `tests/` - pytest suite (agent checks, LLM judges, replay, eval helpers)
- `data/` - 8 source PDFs plus `SOURCES.md` provenance
- `homework/week3-agents/answers.md` - week-3 homework notes
- `homework/week4-testing/answers.md` - week-4 testing homework
