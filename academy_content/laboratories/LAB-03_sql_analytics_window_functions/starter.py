"""Starter template for LAB-03: SQL Analytics & Window Functions."""
from __future__ import annotations
import sqlite3


def paid_totals_per_user(conn: sqlite3.Connection) -> list[tuple[str, float]]:
    """Return [(user_id, total_paid_amount)] for ALL users (0.0 if none), ordered by user_id ASC."""
    raise NotImplementedError("Implement paid_totals_per_user")


def past_only_rolling_avg_paid(conn: sqlite3.Connection, window: int = 2) -> list[tuple[str, int, float | None]]:
    """Return [(user_id, order_day, past_window_avg)] over paid orders ONLY, excluding current row."""
    raise NotImplementedError("Implement past_only_rolling_avg_paid")


def non_pro_users_including_null(conn: sqlite3.Connection) -> list[str]:
    """Return sorted user_ids whose tier is NOT 'pro' (must include NULL tiers!)."""
    raise NotImplementedError("Implement non_pro_users_including_null")
