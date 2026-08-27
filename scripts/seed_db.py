"""Create and populate the support database.

Run once before the app: `python scripts/seed_db.py`. Pass --reset to start from
an empty file, which is the only way to get the seeded ticket numbers back after
the app has raised live ones.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustline import database as db          # noqa: E402
from trustline.config import DB_PATH          # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed the TrustLine support database.")
    parser.add_argument("--reset", action="store_true", help="delete the database first")
    parser.add_argument("--tickets", type=int, default=36, help="how many tickets to seed")
    args = parser.parse_args()

    if args.reset and DB_PATH.exists():
        DB_PATH.unlink()
        print(f"Removed {DB_PATH}")

    summary = db.seed_database(tickets=args.tickets)
    print(f"Database: {DB_PATH}")
    print(f"Customers: {summary['customers']}   Tickets: {summary['tickets']}")
    for status, count in summary["status_counts"].items():
        print(f"  {status:<12} {count}")

    print("\nSample tickets you can quote in the UI:")
    for ticket in db.list_tickets()[:5]:
        print(f"  #{ticket['ticket_number']}  {ticket['status']:<12} "
              f"{ticket['customer_name']:<16} {ticket['category']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
