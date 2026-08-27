"""Run the three sample flows from the brief, plus the edge cases it implies.

This is the fastest way to see the whole system work. It runs in rule-based mode
without an API key and in LLM mode with one, and prints the agent path for each
turn so the routing is visible rather than implied.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustline import database as db                       # noqa: E402
from trustline.config import has_api_key                   # noqa: E402
from trustline.orchestrator import SupportDesk             # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the sample agent flows.")
    parser.add_argument("--no-llm", action="store_true",
                        help="force rule-based mode even if a key is present")
    args = parser.parse_args()

    db.init_db()
    if not db.list_customers():
        db.seed_database()
    customer = db.list_customers()[0]

    # The brief's example 3 quotes a status lookup, so pick a real ticket.
    known = next((t for t in db.list_tickets() if t["status"] == "Resolved"),
                 db.list_tickets()[0])

    desk = SupportDesk.create(use_llm=not args.no_llm)
    print(f"Mode: {desk.mode}   Customer: {customer['name']} ({customer['customer_id']})")
    if desk.mode == "rule-based" and not args.no_llm and not has_api_key():
        print("(No ANTHROPIC_API_KEY - replies use the brief's exact templates.)")
    print("=" * 78)

    messages = [
        "Thanks for sorting out my net banking login issue.",
        "My debit card replacement still hasn't arrived.",
        f"Could you check the status of ticket {known['ticket_number']}?",
        "Any update on that one?",                      # exercises memory
        "Could you check the status of ticket 100001?",  # unknown ticket
        "What are your branch opening hours?",           # query with no ticket
    ]

    for i, message in enumerate(messages, 1):
        result = desk.handle(message, customer)
        path = " -> ".join(["Classifier", result["agent"]])
        print(f"\n{i}. User: {message}")
        print(f"   Path: {path}  [{result['classification']} "
              f"{result['confidence']:.0%}, {result['classifier_source']}]")
        print(f"   DB:   {result['db_action']}"
              + (f" #{result['ticket_number']}" if result["ticket_number"] else ""))
        print(f"   Bot:  {result['response']}")

    print("\n" + "=" * 78)
    print("Log stats:", db.log_stats())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
