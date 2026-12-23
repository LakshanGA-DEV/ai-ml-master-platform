"""Deterministic risk-tiered action scenarios for LAB-39."""
from __future__ import annotations

def generate_action_requests() -> list[dict]:
    return [
        {"action_id": "a1", "tool": "search_docs", "tier": "read_only", "human_decision": None},
        {"action_id": "a2", "tool": "create_draft", "tier": "reversible_write", "human_decision": None},
        {"action_id": "a3", "tool": "send_email", "tier": "irreversible_external", "human_decision": "approved"},
        {"action_id": "a4", "tool": "delete_prod_db", "tier": "irreversible_external", "human_decision": "timeout"},
    ]
