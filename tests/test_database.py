"""The database layer: uniqueness, status vocabulary, and audit logging."""
from __future__ import annotations

import pytest

from trustline import database as db
from trustline.config import TICKET_MAX, TICKET_MIN


def test_seed_creates_customers_and_tickets(db_path):
    assert len(db.list_customers(db_path)) == 8
    assert len(db.list_tickets(db_path=db_path)) == 12


def test_generated_ticket_numbers_are_six_digits(db_path):
    for _ in range(25):
        number = db.generate_ticket_number(db_path)
        assert len(number) == 6 and number.isdigit()
        assert TICKET_MIN <= int(number) <= TICKET_MAX


def test_generated_numbers_avoid_existing_tickets(db_path):
    taken = {t["ticket_number"] for t in db.list_tickets(db_path=db_path)}
    assert all(db.generate_ticket_number(db_path) not in taken for _ in range(50))


def test_created_tickets_are_unique_across_many_inserts(db_path):
    numbers = {
        db.create_ticket("CUST001", f"issue {i}", db_path=db_path)["ticket_number"]
        for i in range(40)
    }
    assert len(numbers) == 40


def test_new_ticket_is_unresolved(db_path):
    ticket = db.create_ticket("CUST001", "card not delivered", db_path=db_path)
    assert ticket["status"] == "Open"
    assert ticket["resolution_note"] is None


def test_duplicate_pinned_number_is_rejected(db_path):
    db.create_ticket("CUST001", "first", ticket_number="123456", db_path=db_path)
    # Silently reassigning would let a reply quote a number pointing at someone
    # else's ticket, so the pinned path must raise instead.
    with pytest.raises(Exception):
        db.create_ticket("CUST002", "second", ticket_number="123456", db_path=db_path)


def test_unknown_status_is_rejected(db_path):
    with pytest.raises(ValueError):
        db.create_ticket("CUST001", "x", status="Pending", db_path=db_path)


def test_get_ticket_returns_none_for_unknown_number(db_path):
    assert db.get_ticket("000001", db_path) is None


def test_update_status_round_trips(db_path):
    number = db.create_ticket("CUST001", "x", db_path=db_path)["ticket_number"]
    updated = db.update_ticket_status(number, "Resolved", note="fixed", db_path=db_path)
    assert updated["status"] == "Resolved"
    assert db.get_ticket(number, db_path)["resolution_note"] == "fixed"


def test_agent_logs_record_runs(db_path):
    db.clear_logs(db_path)
    db.log_agent_run({"run_id": "abc", "route": "query_handler", "success": True,
                      "latency_ms": 12.0}, db_path)
    stats = db.log_stats(db_path)
    assert stats["runs"] == 1 and stats["success_rate"] == 1.0
