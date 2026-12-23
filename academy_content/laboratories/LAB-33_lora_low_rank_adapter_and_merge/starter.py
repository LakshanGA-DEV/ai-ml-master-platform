"""Starter code for LAB-33: LoRA Low-Rank Adapter & Lossless Merge."""
from __future__ import annotations
import numpy as np

class LoRALinear:
    def __init__(self, W0: np.ndarray, rank: int = 4, alpha: float = 8.0, seed: int = 42):
        self.W0 = np.asarray(W0, dtype=np.float64).copy()
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        raise NotImplementedError("Initialize A and zero-init B")

    def forward(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement LoRALinear.forward")

    def merge_weights(self) -> np.ndarray:
        raise NotImplementedError("Implement LoRALinear.merge_weights")

    def trainable_param_count(self) -> int:
        raise NotImplementedError("Implement trainable_param_count")
