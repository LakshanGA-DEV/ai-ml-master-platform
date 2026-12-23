"""Verified reference solution for LAB-01."""
import numpy as np

def log_sum_exp(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    m = np.max(z, axis=-1, keepdims=True)
    return (m + np.log(np.sum(np.exp(z - m), axis=-1, keepdims=True))).squeeze(-1)

def stable_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    lse = log_sum_exp(z)[..., None]
    return np.exp(z - lse)

def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    a2 = np.sum(A_arr * A_arr, axis=1, keepdims=True)
    b2 = np.sum(B_arr * B_arr, axis=1, keepdims=True).T
    d2 = a2 + b2 - 2.0 * (A_arr @ B_arr.T)
    return np.maximum(d2, 0.0)
