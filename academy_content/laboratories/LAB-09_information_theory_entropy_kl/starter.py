"""Starter template for LAB-09: Entropy, Cross-Entropy & KL."""
from __future__ import annotations
import numpy as np


def shannon_entropy(p: np.ndarray, base: str = "nats") -> float:
    """Compute Shannon entropy in 'nats' (ln) or 'bits' (log2), handling exact 0s cleanly."""
    raise NotImplementedError("Implement shannon_entropy")


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute D_KL(P || Q) in nats. Return np.inf if q[i]==0 where p[i]>0."""
    raise NotImplementedError("Implement kl_divergence")


def cross_entropy_probs(p: np.ndarray, q: np.ndarray) -> float:
    """Compute H(P, Q) = -sum p_i ln(q_i) in nats."""
    raise NotImplementedError("Implement cross_entropy_probs")


def stable_cross_entropy_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    """Compute mean batch cross-entropy from 2D raw logits (N, K) and integer targets (N,)."""
    raise NotImplementedError("Implement stable_cross_entropy_from_logits")
