"""Starter code for LAB-34: Int4 Quantization & KV-Cache Budget."""
from __future__ import annotations
import numpy as np

def quantize_per_tensor_int4(W: np.ndarray) -> np.ndarray:
    raise NotImplementedError("Implement quantize_per_tensor_int4")

def quantize_groupwise_int4(W: np.ndarray, group_size: int = 16) -> np.ndarray:
    raise NotImplementedError("Implement quantize_groupwise_int4")

def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, batch_size: int, bytes_per_elem: int = 2) -> int:
    raise NotImplementedError("Implement kv_cache_bytes")
