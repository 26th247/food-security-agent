.PHONY: install test test-offline retrieval app label evals evals-judge quality synthetic synthetic-judge explore

DATA ?= evals/evals_run_2026-12-06_results.json
SYNTHETIC_DATA ?= evals/evals_run_2026-12-06_synthetic.json

install:
	uv sync --group dev

test:
	uv run pytest

test-offline:
	uv run pytest tests/test_evals.py tests/test_retrieval.py tests/test_trace_replay.py tests/test_synthetic.py -q

retrieval:
	uv run python evals/evaluate_retrieval.py

app:
	uv run streamlit run app.py --server.address 127.0.0.1

label:
	uv run streamlit run evals/label_evals.py

evals:
	uv run python evals/run_agent_evals.py

evals-judge:
	uv run python evals/evaluate_judge.py --data $(DATA)

quality:
	uv run python evals/run_evals.py

synthetic:
	uv run python evals/generate_synthetic.py
	uv run python evals/run_evals_synthetic.py

synthetic-judge:
	uv run python evals/run_judges_synthetic.py --data $(SYNTHETIC_DATA)

explore:
	uv run streamlit run evals/explore_synthetic.py
