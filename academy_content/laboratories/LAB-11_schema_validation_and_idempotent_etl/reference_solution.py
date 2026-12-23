"""Reference solution for LAB-11: Schema Validation & Idempotent SQLite ETL."""
from __future__ import annotations
import sqlite3
from jsonschema import Draft202012Validator

def init_events_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            amount_usd REAL NOT NULL CHECK(amount_usd >= 0.0),
            status TEXT NOT NULL
        )"""
    )
    conn.commit()

def validate_and_split_events(records: list[dict], schema: dict) -> tuple[list[dict], list[dict]]:
    validator = Draft202012Validator(schema)
    valid, quarantined = [], []
    for rec in records:
        errs = sorted(validator.iter_errors(rec), key=lambda e: list(e.path))
        if errs:
            quarantined.append({"record": rec, "error": errs[0].message})
        else:
            valid.append(rec)
    return valid, quarantined

def upsert_events_idempotent(conn: sqlite3.Connection, valid_records: list[dict]) -> int:
    init_events_table(conn)
    with conn:
        for rec in valid_records:
            conn.execute(
                """INSERT INTO events (event_id, user_id, amount_usd, status)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(event_id) DO UPDATE SET
                       user_id=excluded.user_id,
                       amount_usd=excluded.amount_usd,
                       status=excluded.status""",
                (rec["event_id"], rec["user_id"], float(rec["amount_usd"]), rec["status"]),
            )
    return conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
