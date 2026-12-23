"""Deterministic messy event generator for LAB-11."""
from __future__ import annotations

EVENT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["event_id", "user_id", "amount_usd", "status"],
    "additionalProperties": False,
    "properties": {
        "event_id": {"type": "string", "minLength": 3},
        "user_id": {"type": "string", "minLength": 2},
        "amount_usd": {"type": "number", "minimum": 0.0, "maximum": 100000.0},
        "status": {"type": "string", "enum": ["paid", "refunded", "pending"]},
    },
}

def generate_lab11_events() -> list[dict]:
    return [
        {"event_id": "evt-001", "user_id": "u10", "amount_usd": 49.5, "status": "paid"},
        {"event_id": "evt-002", "user_id": "u11", "amount_usd": 120.0, "status": "pending"},
        {"event_id": "evt-003", "user_id": "u12", "amount_usd": -15.0, "status": "paid"},       # bad: negative
        {"event_id": "evt-004", "user_id": "u13", "amount_usd": 25.0, "status": "cancelled"},    # bad: enum
        {"event_id": "evt-005", "user_id": "u14", "amount_usd": 80.0, "status": "refunded", "extra": 1},  # bad: extra
        {"event_id": "evt-006", "user_id": "u15", "amount_usd": 19.99, "status": "paid"},
    ]
