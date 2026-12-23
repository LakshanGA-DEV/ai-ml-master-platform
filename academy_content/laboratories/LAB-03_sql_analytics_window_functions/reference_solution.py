"""Reference solution for LAB-03: SQL Analytics & Window Functions."""
from __future__ import annotations
import sqlite3


def paid_totals_per_user(conn: sqlite3.Connection) -> list[tuple[str, float]]:
    rows = conn.execute(
        """
        SELECT u.user_id, COALESCE(SUM(o.amount), 0.0) AS total_paid
        FROM users u
        LEFT JOIN orders o
          ON u.user_id = o.user_id AND o.status = 'paid'
        GROUP BY u.user_id
        ORDER BY u.user_id ASC
        """
    ).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def past_only_rolling_avg_paid(conn: sqlite3.Connection, window: int = 2) -> list[tuple[str, int, float | None]]:
    w = int(window)
    rows = conn.execute(
        f"""
        SELECT user_id, order_day,
               AVG(amount) OVER (
                 PARTITION BY user_id
                 ORDER BY order_day ASC, order_id ASC
                 ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING
               ) AS past_avg
        FROM orders
        WHERE status = 'paid'
        ORDER BY user_id ASC, order_day ASC
        """
    ).fetchall()
    return [(r[0], int(r[1]), None if r[2] is None else float(r[2])) for r in rows]


def non_pro_users_including_null(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT user_id FROM users WHERE tier IS NULL OR tier != 'pro' ORDER BY user_id ASC"
    ).fetchall()
    return [r[0] for r in rows]
