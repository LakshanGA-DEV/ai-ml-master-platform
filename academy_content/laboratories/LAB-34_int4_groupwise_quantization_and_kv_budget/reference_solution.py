"""Reference solution for LAB-34: Int4 Quantization & KV-Cache Budget."""
from __future__ import annotations
import numpy as np

def _sym_q4(block: np.ndarray) -> np.ndarray:
    amax = float(np.max(np.abs(block)))
    if amax < 1e-12:
        return np.zeros_like(block)
    scale = amax / 7.0
    q = np.clip(np.round(block / scale), -7, 7)
    return q * scale

def quantize_per_tensor_int4(W: np.ndarray) -> np.ndarray:
    return _sym_q4(np.asarray(W, dtype=np.float64))

def quantize_groupwise_int4(W: np.ndarray, group_size: int = 16) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    flat = W.reshape(-1)
    out = np.empty_like(flat)
    for start in range(0, len(flat), group_size):
        end = min(start + group_size, len(flat))
        out[start:end] = _sym_q4(flat[start:end])
    return out.reshape(W.shape)

def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, batch_size: int, bytes_per_elem: int = 2) -> int:
    return int(2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * bytes_per_elem)
