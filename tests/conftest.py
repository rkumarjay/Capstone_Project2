"""Shared fixtures. Every test runs against a throwaway database file.

`db_path` is threaded explicitly through the agents rather than monkeypatching
config, so a failing test can never touch the developer's real support.db.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustline import database as db            # noqa: E402
from trustline.orchestrator import SupportDesk  # noqa: E402


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "test_support.db"
    db.seed_database(path, tickets=12, seed=42)
    return path


@pytest.fixture
def customer(db_path) -> dict:
    return db.list_customers(db_path)[0]


@pytest.fixture
def desk(db_path) -> SupportDesk:
    """A rule-based desk: no API key, no network, fully deterministic."""
    return SupportDesk(llm=None, db_path=db_path, write_logs=False)
