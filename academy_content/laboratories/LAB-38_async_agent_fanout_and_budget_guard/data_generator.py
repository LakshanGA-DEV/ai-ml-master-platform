"""Deterministic simulated async tool workload for LAB-38."""
from __future__ import annotations

def generate_tool_specs() -> list[dict]:
    return [
        {"id": "t1", "delay": 0.02, "cost": 0.01, "result": "ok-1"},
        {"id": "t2", "delay": 0.02, "cost": 0.01, "result": "ok-2"},
        {"id": "t3", "delay": 0.25, "cost": 0.01, "result": "slow-3"},  # triggers timeout
        {"id": "t4", "delay": 0.02, "cost": 0.01, "result": "ok-4"},
    ]
