"""Reference solution for LAB-40: Single vs Multi-Agent Eval & Citation Provenance."""
from __future__ import annotations
import numpy as np

def paired_bootstrap_ci(scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    diffs = np.asarray(scores_b, dtype=np.float64) - np.asarray(scores_a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.array([float(np.mean(diffs[rng.integers(0, n, size=n)])) for _ in range(n_boot)])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(np.mean(diffs)), float(lo), float(hi)

def evaluate_citation_grounding(claims: list[dict], sources: dict[str, str]) -> float:
    if not claims:
        return 0.0
    grounded = 0
    for c in claims:
        sid = c.get("source_id")
        span = c.get("evidence_span", "").strip().lower()
        if sid in sources and span and span in sources[sid].lower():
            grounded += 1
    return grounded / len(claims)

def compare_agent_architectures(single_runs: list[dict], multi_runs: list[dict]) -> dict:
    s_scores = np.array([r["score"] for r in single_runs])
    m_scores = np.array([r["score"] for r in multi_runs])
    mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(s_scores, m_scores)
    s_tok = float(np.mean([r["tokens"] for r in single_runs]))
    m_tok = float(np.mean([r["tokens"] for r in multi_runs]))
    return {
        "mean_gain": mean_diff,
        "ci_95": (ci_lo, ci_hi),
        "statistically_positive": ci_lo > 0.0,
        "token_overhead_ratio": m_tok / max(s_tok, 1.0),
    }
