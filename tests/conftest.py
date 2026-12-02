"""Shared fixtures for food-security agent tests."""

from pathlib import Path
from time import time

import pytest
from dotenv import load_dotenv

from food_security_agent.agent import FoodSecurityAgentConfig, create_agent
from food_security_agent.tools import create_report_tools

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def agent():
    t0 = time()
    tools = create_report_tools(DATA_DIR, use_cache=True)
    built = create_agent(FoodSecurityAgentConfig(), tools)
    print(f"loading agent took {time() - t0:.2f}s")
    return built
