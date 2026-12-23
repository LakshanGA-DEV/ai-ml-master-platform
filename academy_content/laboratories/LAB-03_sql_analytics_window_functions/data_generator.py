"""Deterministic in-memory SQLite database generator for LAB-03."""
from __future__ import annotations
import sqlite3


def create_lab03_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("CREATE TABLE users (user_id TEXT PRIMARY KEY, tier TEXT)")
    conn.execute(
        "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(user_id), "
        "order_day INTEGER NOT NULL, amount REAL NOT NULL, status TEXT NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO users VALUES (?, ?)",
        [("U1", "pro"), ("U2", "free"), ("U3", None), ("U4", "pro")],
    )
    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
        [
            (1, "U1", 1, 10.0, "paid"),
            (2, "U1", 2, 20.0, "paid"),
            (3, "U1", 3, 30.0, "paid"),
            (4, "U1", 4, 100.0, "paid"),
            (5, "U2", 1, 50.0, "cancelled"),
            (6, "U2", 2, 40.0, "paid"),
            (7, "U3", 1, 15.0, "paid"),
        ],
    )
    conn.commit()
    return conn
