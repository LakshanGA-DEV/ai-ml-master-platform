"""Verified reference solution for LAB-35."""
from data_generator import PermanentToolError, TransientToolError

class CircuitOpenError(RuntimeError):
    pass

class ResilientToolRunner:
    def __init__(self, max_retries: int = 2, base_delay: float = 0.5, cap_delay: float = 4.0, breaker_threshold: int = 3):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.cap_delay = cap_delay
        self.breaker_threshold = breaker_threshold
        self.consecutive_failures = 0
        self.breaker_open = False
        self.recorded_delays = []

    def execute(self, tool_fn, payload: dict, idempotency_key: str):
        if self.breaker_open:
            raise CircuitOpenError("Circuit breaker is open.")
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                res = tool_fn(payload, idempotency_key=idempotency_key)
                self.consecutive_failures = 0
                return res
            except PermanentToolError:
                raise
            except TransientToolError as exc:
                last_err = exc
                self.consecutive_failures += 1
                if self.consecutive_failures >= self.breaker_threshold:
                    self.breaker_open = True
                    break
                if attempt < self.max_retries:
                    delay = min(self.cap_delay, self.base_delay * (2 ** attempt))
                    self.recorded_delays.append(delay)
        assert last_err is not None
        raise last_err
