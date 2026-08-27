"""The support database - the single owner of every SQL statement in the project.

No agent builds or runs SQL. They call the functions here, which means ticket
uniqueness, status vocabulary and audit logging are enforced in one place rather
than trusted to a prompt.

Three tables:
  customers        - who is talking to us, so replies can be personalised
  support_tickets  - the table the brief names, keyed by the 6-digit number
  agent_logs       - one row per agent run, for the Part-2 logging requirement
"""
from __future__ import annotations

import random
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import (
    DB_PATH,
    TICKET_CATEGORIES,
    TICKET_MAX,
    TICKET_MIN,
    TICKET_PRIORITIES,
    TICKET_STATUSES,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id  TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT,
    segment      TEXT,
    joined_on    TEXT
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_number   TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
    category        TEXT NOT NULL,
    description     TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN
                        ('Open','In Progress','Escalated','Resolved','Closed')),
    priority        TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    resolution_note TEXT
);

CREATE TABLE IF NOT EXISTS agent_logs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL,
    ts                TEXT NOT NULL,
    customer_id       TEXT,
    user_message      TEXT,
    classification    TEXT,
    confidence        REAL,
    classifier_source TEXT,
    route             TEXT,
    agent             TEXT,
    response          TEXT,
    ticket_number     TEXT,
    db_action         TEXT,
    success           INTEGER,
    error             TEXT,
    latency_ms        REAL
);

CREATE INDEX IF NOT EXISTS idx_tickets_customer ON support_tickets(customer_id);
CREATE INDEX IF NOT EXISTS idx_logs_run ON agent_logs(run_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def connect(db_path: Path | str | None = None):
    """Yield a row-dict connection with foreign keys on, committing on success."""
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# An anonymous session still has to be able to raise a ticket, and
# support_tickets.customer_id is a real foreign key - so the guest is a real
# row, created with the schema rather than improvised at insert time.
GUEST_CUSTOMER = {
    "customer_id": "CUST000", "name": "Guest", "email": None,
    "segment": "Unidentified", "joined_on": None,
}


def init_db(db_path: Path | str | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
    upsert_customer(dict(GUEST_CUSTOMER), db_path)


# ----------------------------------------------------------------- customers
def upsert_customer(customer: dict, db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """INSERT INTO customers (customer_id, name, email, segment, joined_on)
               VALUES (:customer_id, :name, :email, :segment, :joined_on)
               ON CONFLICT(customer_id) DO UPDATE SET
                   name=excluded.name, email=excluded.email,
                   segment=excluded.segment""",
            customer,
        )


def get_customer(customer_id: str, db_path=None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
        ).fetchone()
    return dict(row) if row else None


def list_customers(db_path=None, *, include_guest: bool = False) -> list[dict]:
    sql = "SELECT * FROM customers"
    if not include_guest:
        sql += f" WHERE customer_id != '{GUEST_CUSTOMER['customer_id']}'"
    sql += " ORDER BY name"
    with connect(db_path) as conn:
        rows = conn.execute(sql).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------- tickets
def generate_ticket_number(db_path=None, *, rng: random.Random | None = None) -> str:
    """Return a 6-digit number that is not already in support_tickets.

    Uniqueness is checked against the table rather than assumed from the random
    draw, and the PRIMARY KEY is the real guarantee - if two callers race, the
    second INSERT fails loudly instead of silently overwriting a live ticket.
    """
    rng = rng or random.SystemRandom()
    with connect(db_path) as conn:
        taken = {r[0] for r in conn.execute("SELECT ticket_number FROM support_tickets")}
    span = TICKET_MAX - TICKET_MIN + 1
    if len(taken) >= span:  # pragma: no cover - would need 900k tickets
        raise RuntimeError("Ticket number space exhausted.")
    while True:
        candidate = str(rng.randint(TICKET_MIN, TICKET_MAX))
        if candidate not in taken:
            return candidate


def create_ticket(
    customer_id: str,
    description: str,
    *,
    category: str = "Other",
    priority: str = "Medium",
    status: str = "Open",
    ticket_number: str | None = None,
    db_path=None,
) -> dict:
    """Insert a new unresolved ticket and return the stored row.

    Retries on the (astronomically unlikely) primary-key collision so a race
    between two concurrent negative-feedback turns cannot lose a ticket.
    """
    if status not in TICKET_STATUSES:
        raise ValueError(f"Unknown status {status!r}; expected one of {TICKET_STATUSES}")
    ts = now_iso()
    for _ in range(5):
        number = ticket_number or generate_ticket_number(db_path)
        try:
            with connect(db_path) as conn:
                conn.execute(
                    """INSERT INTO support_tickets
                       (ticket_number, customer_id, category, description, status,
                        priority, created_at, updated_at, resolution_note)
                       VALUES (?,?,?,?,?,?,?,?,NULL)""",
                    (number, customer_id, category, description, status,
                     priority, ts, ts),
                )
            return get_ticket(number, db_path)
        except sqlite3.IntegrityError:
            if ticket_number is not None:
                raise  # caller pinned the number; don't silently pick another
    raise RuntimeError("Could not allocate a unique ticket number after 5 attempts.")


def get_ticket(ticket_number: str, db_path=None) -> dict | None:
    """Look a ticket up by its number. Returns None when it does not exist."""
    with connect(db_path) as conn:
        row = conn.execute(
            """SELECT t.*, c.name AS customer_name
               FROM support_tickets t
               LEFT JOIN customers c ON c.customer_id = t.customer_id
               WHERE t.ticket_number = ?""",
            (str(ticket_number).strip(),),
        ).fetchone()
    return dict(row) if row else None


def update_ticket_status(
    ticket_number: str, status: str, *, note: str | None = None, db_path=None
) -> dict | None:
    if status not in TICKET_STATUSES:
        raise ValueError(f"Unknown status {status!r}; expected one of {TICKET_STATUSES}")
    with connect(db_path) as conn:
        cur = conn.execute(
            """UPDATE support_tickets
               SET status = ?, updated_at = ?, resolution_note = COALESCE(?, resolution_note)
               WHERE ticket_number = ?""",
            (status, now_iso(), note, str(ticket_number).strip()),
        )
        if cur.rowcount == 0:
            return None
    return get_ticket(ticket_number, db_path)


def list_tickets(customer_id: str | None = None, db_path=None) -> list[dict]:
    sql = """SELECT t.*, c.name AS customer_name
             FROM support_tickets t
             LEFT JOIN customers c ON c.customer_id = t.customer_id"""
    params: tuple = ()
    if customer_id:
        sql += " WHERE t.customer_id = ?"
        params = (customer_id,)
    sql += " ORDER BY t.created_at DESC"
    with connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def ticket_status_counts(db_path=None) -> dict[str, int]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS n FROM support_tickets GROUP BY status"
        ).fetchall()
    counts = {s: 0 for s in TICKET_STATUSES}
    counts.update({r["status"]: r["n"] for r in rows})
    return counts


# ---------------------------------------------------------------- agent logs
LOG_FIELDS = (
    "run_id", "ts", "customer_id", "user_message", "classification", "confidence",
    "classifier_source", "route", "agent", "response", "ticket_number",
    "db_action", "success", "error", "latency_ms",
)


def log_agent_run(entry: dict, db_path=None) -> None:
    row = {k: entry.get(k) for k in LOG_FIELDS}
    row["ts"] = row["ts"] or now_iso()
    row["success"] = int(bool(row["success"]))
    with connect(db_path) as conn:
        conn.execute(
            f"INSERT INTO agent_logs ({','.join(LOG_FIELDS)}) "
            f"VALUES ({','.join(':' + f for f in LOG_FIELDS)})",
            row,
        )


def list_logs(limit: int = 200, db_path=None) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM agent_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def log_stats(db_path=None) -> dict:
    with connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM agent_logs").fetchone()[0]
        ok = conn.execute("SELECT COUNT(*) FROM agent_logs WHERE success = 1").fetchone()[0]
        by_route = conn.execute(
            "SELECT route, COUNT(*) n FROM agent_logs GROUP BY route"
        ).fetchall()
        latency = conn.execute(
            "SELECT AVG(latency_ms) FROM agent_logs WHERE latency_ms IS NOT NULL"
        ).fetchone()[0]
    return {
        "runs": total,
        "successes": ok,
        "failures": total - ok,
        "success_rate": round(ok / total, 4) if total else None,
        "by_route": {r["route"] or "unrouted": r["n"] for r in by_route},
        "mean_latency_ms": round(latency, 1) if latency else None,
    }


def clear_logs(db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute("DELETE FROM agent_logs")


# ------------------------------------------------------------------- seeding
SEED_CUSTOMERS = [
    ("CUST001", "Priya Sharma",    "priya.sharma@example.com",   "Premier"),
    ("CUST002", "Daniel Okafor",   "daniel.okafor@example.com",  "Retail"),
    ("CUST003", "Mei Lin Tan",     "meilin.tan@example.com",     "Business"),
    ("CUST004", "Arjun Mehta",     "arjun.mehta@example.com",    "Retail"),
    ("CUST005", "Sofia Rossi",     "sofia.rossi@example.com",    "Premier"),
    ("CUST006", "James Whitfield", "james.whitfield@example.com","Retail"),
    ("CUST007", "Aisha Bello",     "aisha.bello@example.com",    "Business"),
    ("CUST008", "Tomas Novak",     "tomas.novak@example.com",    "Retail"),
]

SEED_ISSUES = [
    ("Cards", "Debit card replacement not delivered after 14 days."),
    ("Cards", "Credit card charged twice for the same online purchase."),
    ("Net Banking", "Unable to log in to net banking - password reset loop."),
    ("Net Banking", "Beneficiary added but transfers keep failing."),
    ("Loans", "Home loan EMI debited twice this month."),
    ("Loans", "Personal loan foreclosure statement not received."),
    ("Accounts", "Account statement for last quarter is missing transactions."),
    ("Accounts", "Joint account holder name spelled incorrectly."),
    ("Payments", "UPI payment debited but not credited to the merchant."),
    ("Payments", "Standing instruction for utility bill did not execute."),
    ("Mobile App", "App crashes on the funds transfer screen."),
    ("Mobile App", "Biometric login stopped working after the last update."),
]


def seed_database(db_path=None, *, tickets: int = 36, seed: int = 7) -> dict:
    """Populate an empty database with customers and a spread of tickets.

    The brief supplies no dataset, so the support history is synthetic. It is
    generated from a fixed seed, which keeps ticket numbers stable across runs -
    important because the demo script and the tests quote them.
    """
    rng = random.Random(seed)
    init_db(db_path)
    for cid, name, email, segment in SEED_CUSTOMERS:
        joined = (datetime(2021, 1, 1) + timedelta(days=rng.randint(0, 1400))).date().isoformat()
        upsert_customer(
            {"customer_id": cid, "name": name, "email": email,
             "segment": segment, "joined_on": joined},
            db_path,
        )

    # Weighted so the demo shows a realistic mix rather than a uniform one.
    status_pool = (["Resolved"] * 12 + ["Open"] * 9 + ["In Progress"] * 8
                   + ["Escalated"] * 4 + ["Closed"] * 5)
    for i in range(tickets):
        cid = SEED_CUSTOMERS[rng.randrange(len(SEED_CUSTOMERS))][0]
        category, description = SEED_ISSUES[i % len(SEED_ISSUES)]
        status = status_pool[rng.randrange(len(status_pool))]
        opened = datetime.now(timezone.utc) - timedelta(days=rng.randint(1, 120))
        number = generate_ticket_number(db_path, rng=rng)
        note = "Closed after customer confirmation." if status in ("Resolved", "Closed") else None
        with connect(db_path) as conn:
            conn.execute(
                """INSERT OR IGNORE INTO support_tickets
                   (ticket_number, customer_id, category, description, status,
                    priority, created_at, updated_at, resolution_note)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (number, cid, category, description, status,
                 TICKET_PRIORITIES[rng.randrange(len(TICKET_PRIORITIES))],
                 opened.replace(microsecond=0).isoformat(),
                 (opened + timedelta(days=rng.randint(0, 5))).replace(microsecond=0).isoformat(),
                 note),
            )
    return {
        "customers": len(SEED_CUSTOMERS),
        "tickets": len(list_tickets(db_path=db_path)),
        "status_counts": ticket_status_counts(db_path),
        "categories": list(TICKET_CATEGORIES),
    }
