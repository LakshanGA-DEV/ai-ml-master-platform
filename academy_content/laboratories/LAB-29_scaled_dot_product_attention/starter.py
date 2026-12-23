"""Student starter scaffold for LAB-29."""
import numpy as np

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = False):
    """Return (output, attn_weights) for Q:(T, d_k), K:(T, d_k), V:(T, d_v)."""
    raise NotImplementedError("Implement scaled dot-product attention with optional causal mask.")
