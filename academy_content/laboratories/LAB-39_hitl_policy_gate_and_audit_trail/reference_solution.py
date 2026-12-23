"""Reference solution for LAB-39: HITL Policy Gate & Audit Trail."""
from __future__ import annotations
import hashlib, json, sqlite3

class PolicyGate:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS audit_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                action_id TEXT NOT NULL,
                tool TEXT NOT NULL,
                tier TEXT NOT NULL,
                decision TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )"""
        )
        self.conn.commit()

    def _last_hash(self) -> str:
        row = self.conn.execute("SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else "GENESIS"

    def evaluate_action(self, req: dict) -> dict:
        tier = req["tier"]
        if tier in ("read_only", "reversible_write"):
            decision = "allow"
        elif tier == "irreversible_external":
            decision = "allow" if req.get("human_decision") == "approved" else "deny"
        else:
            decision = "deny"  # fail closed on unknown risk tier

        prev_h = self._last_hash()
        payload = json.dumps({"action_id": req["action_id"], "tool": req["tool"], "tier": tier, "decision": decision, "prev_hash": prev_h}, sort_keys=True)
        entry_h = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with self.conn:
            self.conn.execute(
                "INSERT INTO audit_log (action_id, tool, tier, decision, prev_hash, entry_hash) VALUES (?, ?, ?, ?, ?, ?)",
                (req["action_id"], req["tool"], tier, decision, prev_h, entry_h),
            )
        return {"action_id": req["action_id"], "decision": decision, "entry_hash": entry_h}

    def verify_audit_chain(self) -> bool:
        rows = self.conn.execute("SELECT action_id, tool, tier, decision, prev_hash, entry_hash FROM audit_log ORDER BY seq ASC").fetchall()
        expected_prev = "GENESIS"
        for action_id, tool, tier, decision, prev_h, entry_h in rows:
            if prev_h != expected_prev:
                return False
            payload = json.dumps({"action_id": action_id, "tool": tool, "tier": tier, "decision": decision, "prev_hash": prev_h}, sort_keys=True)
            if hashlib.sha256(payload.encode("utf-8")).hexdigest() != entry_h:
                return False
            expected_prev = entry_h
        return True
