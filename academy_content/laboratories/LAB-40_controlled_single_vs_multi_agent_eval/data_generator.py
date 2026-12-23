"""Deterministic single- vs multi-agent benchmark records for LAB-40."""
from __future__ import annotations
import numpy as np

def generate_agent_eval_runs(n: int = 40, seed: int = 42):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.6, 0.85, size=n)
    single = [{"score": float(b), "tokens": 1200} for b in base]
    multi = [{"score": float(min(1.0, b + 0.08 + rng.normal(0, 0.01))), "tokens": 3600} for b in base]
    return single, multi
