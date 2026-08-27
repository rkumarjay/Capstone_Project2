"""End-to-end coordination: routing, memory, logging, and the brief's flows."""
from __future__ import annotations

from trustline import database as db
from trustline.evaluation import (
    CLASSIFICATION_CASES,
    evaluate_classification,
    evaluate_routing,
    summarize,
)
from trustline.orchestrator import SupportDesk


def test_brief_example_one_positive(desk, customer):
    result = desk.handle("Thanks for sorting out my net banking login issue.", customer)
    assert result["classification"] == "Positive Feedback"
    assert result["agent"] == "feedback_handler"
    assert result["db_action"] == "none"


def test_brief_example_two_negative_raises_a_ticket(desk, customer, db_path):
    result = desk.handle("My debit card replacement still hasn't arrived.", customer)
    assert result["classification"] == "Negative Feedback"
    assert result["agent"] == "feedback_handler"
    assert result["db_action"] == "insert"
    assert db.get_ticket(result["ticket_number"], db_path)["status"] == "Open"


def test_brief_example_three_query_reports_status(desk, customer, db_path):
    ticket = db.list_tickets(db_path=db_path)[0]
    result = desk.handle(f"Could you check the status of ticket {ticket['ticket_number']}?",
                         customer)
    assert result["agent"] == "query_handler"
    assert f"marked as: {ticket['status']}." in result["response"]


def test_trace_records_every_step(desk, customer):
    steps = [e["step"] for e in desk.handle("My transfer failed.", customer)["trace"]]
    assert steps == ["classifier", "router", "feedback_handler"]


def test_memory_carries_a_ticket_into_a_follow_up(desk, customer, db_path):
    ticket = db.list_tickets(db_path=db_path)[0]
    desk.handle(f"Status of ticket {ticket['ticket_number']}?", customer)
    follow_up = desk.handle("Any update on that one?", customer)
    assert follow_up["ticket_number"] == ticket["ticket_number"]
    assert any(e["step"] == "memory" for e in follow_up["trace"])


def test_memory_does_not_carry_a_ticket_that_was_never_found(desk, customer):
    desk.handle("Status of ticket 000123?", customer)          # no such ticket
    follow_up = desk.handle("What are your branch opening hours?", customer)
    # The unknown number must not become the referent of an unrelated question.
    assert follow_up["ticket_number"] is None
    assert "000123" not in follow_up["response"]


def test_memory_can_be_bypassed(desk, customer, db_path):
    ticket = db.list_tickets(db_path=db_path)[0]
    desk.handle(f"Status of ticket {ticket['ticket_number']}?", customer)
    follow_up = desk.handle("Any update on that one?", customer, use_memory=False)
    assert follow_up["ticket_number"] is None


def test_runs_are_logged(db_path, customer):
    desk = SupportDesk(llm=None, db_path=db_path, write_logs=True)
    db.clear_logs(db_path)
    desk.handle("My card was declined.", customer)
    stats = db.log_stats(db_path)
    assert stats["runs"] == 1 and stats["failures"] == 0
    assert db.list_logs(db_path=db_path)[0]["route"] == "feedback_handler"


def test_classification_accuracy_on_the_rule_path(desk):
    results = evaluate_classification(desk)
    assert len(results) == len(CLASSIFICATION_CASES)
    # The rule path is the offline guarantee, so it is pinned rather than trended.
    assert results["correct"].mean() == 1.0


def test_routing_success_rate_on_the_rule_path(desk):
    results = evaluate_routing(desk)
    failures = results[~results["routed_successfully"]]
    assert failures.empty, failures[["message", "actual_agent", "requirement"]].to_string()
    assert summarize(routing=results)["routing"]["routing_success_rate"] == 1.0


# ------------------------------------------------------------------- graph
def test_graph_declares_the_documented_plan(desk):
    """The graph is the plan the UI displays, so its shape is pinned."""
    plan = desk.plan()
    assert plan["entry_point"] == "classify"
    assert set(plan["nodes"]) == {"classify", "route", "feedback_handler", "query_handler"}
    assert "classify -> route" in plan["edges"]
    # Both handlers must be reachable from the router, or one agent is dead code.
    assert "route -> feedback_handler" in plan["edges"]
    assert "route -> query_handler" in plan["edges"]


def test_only_the_selected_handler_runs(desk, customer, db_path):
    """A positive message must not touch the query handler, or vice versa."""
    positive = desk.handle("Thanks, brilliant service!", customer)
    assert [e["step"] for e in positive["trace"]] == ["classifier", "router", "feedback_handler"]

    ticket = db.list_tickets(db_path=db_path)[0]
    query = desk.handle(f"Status of ticket {ticket['ticket_number']}?", customer)
    assert [e["step"] for e in query["trace"]] == ["classifier", "router", "query_handler"]


def test_every_run_records_the_plan(desk, customer):
    assert desk.handle("My card failed.", customer)["plan"]["entry_point"] == "classify"
