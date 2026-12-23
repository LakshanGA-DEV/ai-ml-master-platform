"""Starter code for LAB-11: Schema Validation & Idempotent SQLite ETL."""
from __future__ import annotations
import sqlite3

def validate_and_split_events(records: list[dict], schema: dict) -> tuple[list[dict], list[dict]]:
    """Return (valid_records, quarantined_records) using Draft 2020-12 JSON Schema."""
    raise NotImplementedError("Implement validate_and_split_events")

def upsert_events_idempotent(conn: sqlite3.Connection, valid_records: list[dict]) -> int:
    """Atomically upsert valid_records into events table without creating duplicates."""
    raise NotImplementedError("Implement upsert_events_idempotent")
