"""Typed results passed between agents.

The classifier hands a Classification to the orchestrator; every handler returns
an AgentResult. Keeping these as dataclasses rather than loose dicts is what
lets the evaluation harness assert on routing without string-matching prose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Classification:
    """Output of the classifier agent."""

    label: str                      # one of config.LABELS
    confidence: float               # 0.0 - 1.0
    reasoning: str = ""
    source: str = "llm"             # "llm" or "rule" (deterministic fallback)
    ticket_number: str | None = None  # extracted by regex, never by the model

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "reasoning": self.reasoning,
            "source": self.source,
            "ticket_number": self.ticket_number,
        }


@dataclass
class AgentResult:
    """What a downstream handler returns to the orchestrator."""

    agent: str                      # "feedback_handler" | "query_handler"
    response: str                   # the text shown to the customer
    ticket_number: str | None = None
    db_action: str = "none"         # "insert" | "select" | "none"
    success: bool = True
    error: str | None = None
    template_used: str = "llm"      # "llm" or "template" when the guardrail fired
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "agent": self.agent,
            "response": self.response,
            "ticket_number": self.ticket_number,
            "db_action": self.db_action,
            "success": self.success,
            "error": self.error,
            "template_used": self.template_used,
            "details": self.details,
        }


@dataclass
class TraceEvent:
    """One step in a run, surfaced in the Streamlit Logs tab."""

    step: str
    detail: str
    payload: dict = field(default_factory=dict)
    latency_ms: float | None = None

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "detail": self.detail,
            "payload": self.payload,
            "latency_ms": round(self.latency_ms, 1) if self.latency_ms else None,
        }
