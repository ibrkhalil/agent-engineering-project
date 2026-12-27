import copy
import os

import pytest
from dotenv import load_dotenv

load_dotenv()
# app.settings requires MODEL even for tests that never call a model, in case .env isn't set up.
os.environ.setdefault("MODEL", "ollama:llama3.2")


@pytest.fixture(autouse=True)
def reset_lines():
    """change_plan/add_credit mutate the shared LINES dict in place; restore it after each test."""
    from app.tools import LINES

    snapshot = copy.deepcopy(LINES)
    yield
    LINES.clear()
    LINES.update(snapshot)
