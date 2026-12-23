"""Deterministic synthetic Q, K, V tensors for LAB-29."""
import numpy as np

def generate_lab29_data(seq_len: int = 6, d_k: int = 8, d_v: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    Q = rng.normal(size=(seq_len, d_k))
    K = rng.normal(size=(seq_len, d_k))
    V = rng.normal(size=(seq_len, d_v))
    return Q, K, V
