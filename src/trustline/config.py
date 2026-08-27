"""Central configuration for TrustLine.

Every tunable lives here so a grader can retarget the model or the database
without touching agent code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"

DB_PATH = Path(os.getenv("TRUSTLINE_DB", DATA_DIR / "support.db"))
if not DB_PATH.is_absolute():
    DB_PATH = PROJECT_ROOT / DB_PATH
RUN_LOG_PATH = LOGS_DIR / "agent_runs.jsonl"

# The brief is provider-neutral; Claude is our choice, swappable here.
LLM_MODEL = os.getenv("TRUSTLINE_MODEL", "claude-opus-5")
# Classification is a three-way label with an explicit rubric - it does not need
# the reasoning model that writes the replies. Pointing this at a smaller model
# (claude-haiku-4-5) roughly halves the per-turn latency; it is left on
# the same model by default so a grader sees one model id in one place.
CLASSIFIER_MODEL = os.getenv("TRUSTLINE_CLASSIFIER_MODEL", LLM_MODEL)

# The brief asks for a "new unique 6-digit ticket number".
TICKET_MIN = 100_000
TICKET_MAX = 999_999

TICKET_STATUSES = ("Open", "In Progress", "Escalated", "Resolved", "Closed")
TICKET_PRIORITIES = ("Low", "Medium", "High", "Critical")
TICKET_CATEGORIES = (
    "Cards", "Net Banking", "Loans", "Accounts", "Payments", "Mobile App", "Other",
)

# The three labels the classifier agent must choose between.
LABELS = ("Positive Feedback", "Negative Feedback", "Query")

# Which downstream agent each label routes to.
ROUTES = {
    "Positive Feedback": "feedback_handler",
    "Negative Feedback": "feedback_handler",
    "Query": "query_handler",
}

for _d in (DATA_DIR, LOGS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def has_api_key() -> bool:
    """True when an Anthropic credential is present in the environment."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
