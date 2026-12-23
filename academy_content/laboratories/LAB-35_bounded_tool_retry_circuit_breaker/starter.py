"""Student starter scaffold for LAB-35."""
from data_generator import PermanentToolError, TransientToolError

class ResilientToolRunner:
    def __init__(self, max_retries: int = 2, base_delay: float = 0.5, cap_delay: float = 4.0, breaker_threshold: int = 3):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.cap_delay = cap_delay
        self.breaker_threshold = breaker_threshold
        self.consecutive_failures = 0
        self.breaker_open = False

    def execute(self, tool_fn, payload: dict, idempotency_key: str):
        """Execute tool_fn with bounded retries on TransientToolError only; never retry PermanentToolError."""
        raise NotImplementedError("Implement resilient retry + circuit breaker execution.")
