"""Reference solution for LAB-09: Entropy, Cross-Entropy & KL."""
from __future__ import annotations
import numpy as np


def shannon_entropy(p: np.ndarray, base: str = "nats") -> float:
    p = np.asarray(p, dtype=float)
    nz = p[p > 0]
    if base == "bits":
        return float(-np.sum(nz * np.log2(nz)))
    return float(-np.sum(nz * np.log(nz)))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    if np.any(q[mask] <= 0):
        return float(np.inf)
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def cross_entropy_probs(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    if np.any(q[mask] <= 0):
        return float(np.inf)
    return float(-np.sum(p[mask] * np.log(q[mask])))


def stable_cross_entropy_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    z = np.asarray(logits, dtype=float)
    y = np.asarray(targets, dtype=int)
    m = np.max(z, axis=1, keepdims=True)
    log_probs = (z - m) - np.log(np.sum(np.exp(z - m), axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(len(y)), y]))
