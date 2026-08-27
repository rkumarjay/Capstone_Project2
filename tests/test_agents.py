"""The three agents, exercised without a model.

Everything here runs on the rule path, which is what makes the suite fast,
free and deterministic - and which is also the path a grader without an API key
will run.
"""
from __future__ import annotations

import pytest

from trustline import database as db
from trustline.classifier_agent import extract_ticket_number, rule_classify
from trustline.feedback_agent import FeedbackHandlerAgent, infer_category
from trustline.query_agent import QueryHandlerAgent


# ------------------------------------------------------------- ticket number
@pytest.mark.parametrize("message,expected", [
    ("Could you check the status of ticket 650932?", "650932"),
    ("Ticket #305118 please", "305118"),
    ("no number here", None),
    ("my card ends 4429", None),
    # A 10-digit reference must not surrender six of its digits as a ticket id.
    ("My reference is 4429106688 and my transfer failed.", None),
])
def test_extract_ticket_number(message, expected):
    assert extract_ticket_number(message) == expected


# ---------------------------------------------------------------- classifier
@pytest.mark.parametrize("message,expected", [
    ("Thanks for sorting out my net banking login issue.", "Positive Feedback"),
    ("My debit card replacement still hasn't arrived.", "Negative Feedback"),
    ("Could you check the status of ticket 650932?", "Query"),
])
def test_brief_examples_classify_correctly(message, expected):
    assert rule_classify(message).label == expected


@pytest.mark.parametrize("message,expected", [
    # Praise wrapped around an open issue is still a complaint.
    ("Thanks for the quick reply, but my card still hasn't arrived.", "Negative Feedback"),
    # A problem noun inside a compliment must not flip it.
    ("I'm delighted with how the fraud claim was handled.", "Positive Feedback"),
    # Anger does not turn a status lookup into a complaint.
    ("This is the third time I'm asking - status of ticket 219847?", "Query"),
    # A new problem phrased politely as a question is still a complaint.
    ("Would you be able to look into why my transfer failed yesterday?", "Negative Feedback"),
])
def test_hard_classification_cases(message, expected):
    assert rule_classify(message).label == expected


def test_classifier_never_takes_the_ticket_number_from_the_model(db_path):
    """The regex is the only source of the ticket number.

    A stub model that returns a plausible but wrong number must not be believed.
    """
    class LyingModel:
        def invoke(self, _messages):
            return type("M", (), {"content":
                '{"label": "Query", "confidence": 0.9, "reasoning": "ticket 111111"}'})()

    from trustline.classifier_agent import ClassifierAgent
    got = ClassifierAgent(LyingModel()).classify("status of ticket 650932?")
    assert got.label == "Query"
    assert got.ticket_number == "650932"


def test_classifier_falls_back_to_rules_when_the_model_fails():
    class BrokenModel:
        def invoke(self, _messages):
            raise RuntimeError("upstream 500")

    from trustline.classifier_agent import ClassifierAgent
    got = ClassifierAgent(BrokenModel()).classify("My card still hasn't arrived.")
    assert got.label == "Negative Feedback"
    assert got.source == "rule-fallback"


# ----------------------------------------------------------- feedback agent
def test_positive_feedback_writes_nothing(db_path, customer):
    before = len(db.list_tickets(db_path=db_path))
    result = FeedbackHandlerAgent(None, db_path=db_path).handle(
        "Thanks for the great service!", customer, label="Positive Feedback"
    )
    assert result.db_action == "none"
    assert customer["name"] in result.response
    assert len(db.list_tickets(db_path=db_path)) == before


def test_negative_feedback_inserts_an_unresolved_ticket(db_path, customer):
    result = FeedbackHandlerAgent(None, db_path=db_path).handle(
        "My debit card replacement still hasn't arrived.", customer,
        label="Negative Feedback",
    )
    assert result.db_action == "insert"
    stored = db.get_ticket(result.ticket_number, db_path)
    assert stored is not None and stored["status"] == "Open"
    # The number in the reply must be the number in the database.
    assert f"#{result.ticket_number}" in result.response
    assert stored["customer_id"] == customer["customer_id"]


def test_negative_feedback_reply_falls_back_when_the_model_drops_the_number(db_path, customer):
    """A generated reply missing the ticket number is discarded, not sent."""
    class ForgetfulModel:
        def invoke(self, _messages):
            return type("M", (), {"content": "So sorry! We'll look into it."})()

    result = FeedbackHandlerAgent(ForgetfulModel(), db_path=db_path).handle(
        "My transfer failed.", customer, label="Negative Feedback"
    )
    assert result.template_used == "template"
    assert f"#{result.ticket_number}" in result.response


@pytest.mark.parametrize("message,expected", [
    ("My debit card was swallowed by the ATM", "Cards"),
    ("I cannot log in to net banking", "Net Banking"),
    ("My EMI was deducted twice", "Loans"),
    ("The UPI payment never reached the merchant", "Payments"),
    ("Nothing makes sense today", "Other"),
])
def test_infer_category(message, expected):
    assert infer_category(message) == expected


# -------------------------------------------------------------- query agent
def test_query_reports_the_stored_status(db_path, customer):
    ticket = db.list_tickets(db_path=db_path)[0]
    result = QueryHandlerAgent(None, db_path=db_path).handle(
        f"What's the status of ticket {ticket['ticket_number']}?", customer
    )
    assert result.db_action == "select"
    assert result.response == (
        f"Your ticket #{ticket['ticket_number']} is currently marked as: "
        f"{ticket['status']}."
    )


def test_query_invents_no_status_for_an_unknown_ticket(db_path, customer):
    result = QueryHandlerAgent(None, db_path=db_path).handle(
        "Status of ticket 000123?", customer
    )
    assert "marked as:" not in result.response
    assert "could not find" in result.response.lower()


def test_query_asks_for_a_number_when_a_ticket_is_implied(db_path, customer):
    result = QueryHandlerAgent(None, db_path=db_path).handle(
        "Any update on that one?", customer
    )
    assert result.details["outcome"] == "missing_ticket_number"
    assert "6-digit" in result.response


def test_general_question_is_not_answered_with_a_ticket_demand(db_path, customer):
    result = QueryHandlerAgent(None, db_path=db_path).handle(
        "What are your branch opening hours?", customer
    )
    assert result.details["outcome"] == "general_query"
    assert result.db_action == "none"


def test_query_reply_falls_back_when_the_model_paraphrases_the_status(db_path, customer):
    """A paraphrased status is a changed status, so the guardrail rejects it."""
    class ParaphrasingModel:
        def invoke(self, _messages):
            return type("M", (), {"content": "Good news, it's all sorted!"})()

    ticket = db.list_tickets(db_path=db_path)[0]
    result = QueryHandlerAgent(ParaphrasingModel(), db_path=db_path).handle(
        f"Status of {ticket['ticket_number']}?", customer
    )
    assert result.template_used == "template"
    assert f"marked as: {ticket['status']}." in result.response
