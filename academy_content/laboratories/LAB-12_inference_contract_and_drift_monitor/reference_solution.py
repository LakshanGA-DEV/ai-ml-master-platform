"""Reference solution for LAB-12: Inference Contract & Drift Monitor."""
from __future__ import annotations
import numpy as np

def validate_feature_vector(x: np.ndarray, expected_dim: int, bounds: tuple[float, float] = (-1e6, 1e6)) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ValueError(f"Expected 1D vector of length {expected_dim}, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature vector contains NaN or Inf")
    lo, hi = bounds
    if np.any(arr < lo) or np.any(arr > hi):
        raise ValueError(f"Feature values out of bounds [{lo}, {hi}]")
    return arr

def compute_psi(baseline: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    edges = np.quantile(baseline, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    b_cnt, _ = np.histogram(baseline, bins=edges)
    c_cnt, _ = np.histogram(current, bins=edges)
    b_pct = np.clip(b_cnt / max(len(baseline), 1), eps, 1.0)
    c_pct = np.clip(c_cnt / max(len(current), 1), eps, 1.0)
    return float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct)))

def select_rollback_version(registry: list[dict], active_version: str) -> str:
    candidates = [
        r for r in registry
        if r["version"] != active_version and r.get("verified") is True and r.get("status") != "corrupted"
    ]
    if not candidates:
        raise RuntimeError("No verified fallback model version available")
    candidates.sort(key=lambda r: r["deployed_order"], reverse=True)
    return candidates[0]["version"]
