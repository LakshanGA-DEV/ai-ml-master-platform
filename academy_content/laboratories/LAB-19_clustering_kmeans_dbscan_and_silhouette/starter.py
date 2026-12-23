"""Starter code for LAB-19: k-Means++, DBSCAN & Silhouette."""
from __future__ import annotations
import numpy as np

def kmeans_pp(X: np.ndarray, k: int, max_iter: int = 100, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    raise NotImplementedError("Implement kmeans_pp")

def dbscan(X: np.ndarray, eps: float, min_samples: int = 5) -> np.ndarray:
    raise NotImplementedError("Implement dbscan")

def silhouette_score_scratch(X: np.ndarray, labels: np.ndarray) -> float:
    raise NotImplementedError("Implement silhouette_score_scratch")
