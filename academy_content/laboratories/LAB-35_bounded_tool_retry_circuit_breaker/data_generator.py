"""Deterministic mock tool harness for LAB-35."""
class TransientToolError(RuntimeError):
    pass

class PermanentToolError(ValueError):
    pass

class MockFlakyTool:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, payload: dict, idempotency_key: str):
        self.calls.append((payload, idempotency_key))
        idx = len(self.calls) - 1
        out = self.outcomes[min(idx, len(self.outcomes) - 1)]
        if isinstance(out, Exception):
            raise out
        return out
