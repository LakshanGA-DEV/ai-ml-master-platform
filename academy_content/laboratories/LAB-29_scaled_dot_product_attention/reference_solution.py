"""Verified reference solution for LAB-29."""
import numpy as np

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = False):
    T, d_k = Q.shape
    scores = (Q @ K.T) / np.sqrt(float(d_k))
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    weights = exps / np.sum(exps, axis=-1, keepdims=True)
    if causal:
        weights = np.where(np.triu(np.ones((T, T), dtype=bool), k=1), 0.0, weights)
    return weights @ V, weights
