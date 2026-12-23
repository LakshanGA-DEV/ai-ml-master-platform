"""Reference solution for LAB-33: LoRA Low-Rank Adapter & Lossless Merge."""
from __future__ import annotations
import numpy as np

class LoRALinear:
    def __init__(self, W0: np.ndarray, rank: int = 4, alpha: float = 8.0, seed: int = 42):
        self.W0 = np.asarray(W0, dtype=np.float64).copy()
        d_out, d_in = self.W0.shape
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        rng = np.random.default_rng(seed)
        self.A = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(rank, d_in))
        self.B = np.zeros((d_out, rank), dtype=np.float64)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W0.T + self.scale * ((X @ self.A.T) @ self.B.T)

    def step_mse(self, X: np.ndarray, Y: np.ndarray, lr: float = 0.05) -> float:
        pred = self.forward(X)
        err = pred - Y
        loss = float(np.mean(err ** 2))
        dY = (2.0 / err.size) * err
        H = X @ self.A.T  # (n, r)
        dB = self.scale * (dY.T @ H)
        dA = self.scale * ((self.B.T @ dY.T) @ X)
        self.B -= lr * dB
        self.A -= lr * dA
        return loss

    def merge_weights(self) -> np.ndarray:
        return self.W0 + self.scale * (self.B @ self.A)

    def trainable_param_count(self) -> int:
        return int(self.A.size + self.B.size)
