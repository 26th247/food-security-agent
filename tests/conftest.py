"""Shared fixtures for the food security agent tests."""

from pathlib import Path
from time import time

import pytest
from dotenv import load_dotenv

from food_security_agent.agent import FoodSecurityAgentConfig, create_agent
from food_security_agent.tools import create_report_tools
from tests.cost_tracker import display_total_usage, reset_cost_file

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")


def pytest_sessionstart(session):
    reset_cost_file()


def pytest_sessionfinish(session, exitstatus):
    display_total_usage()


@pytest.fixture(scope="module")
def agent():
    """Create the agent once per test module."""
    t0 = time()

    tools = create_report_tools(DATA_DIR, use_cache=True)
    built = create_agent(FoodSecurityAgentConfig(), tools)

    print(f"loading agent took {time() - t0}")
    return built
