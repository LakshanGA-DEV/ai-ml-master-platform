"""Starter code for LAB-39: HITL Policy Gate & Audit Trail."""
from __future__ import annotations
import sqlite3

class PolicyGate:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        raise NotImplementedError("Initialize audit_log table")

    def evaluate_action(self, req: dict) -> dict:
        raise NotImplementedError("Implement PolicyGate.evaluate_action")

    def verify_audit_chain(self) -> bool:
        raise NotImplementedError("Implement PolicyGate.verify_audit_chain")
