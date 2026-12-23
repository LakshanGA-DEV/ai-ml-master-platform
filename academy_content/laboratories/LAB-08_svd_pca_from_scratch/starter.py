"""Starter template for LAB-08: SVD & PCA from Scratch."""
from __future__ import annotations
from typing import Any
import numpy as np


def fit_pca_svd(X: np.ndarray, n_components: int) -> dict[str, Any]:
    """Fit centered SVD PCA with deterministic sign flip (max-abs entry > 0 per component).

    Must return a dict with keys:
      - 'mean': (d,)
      - 'components': (k, d)
      - 'singular_values': (k,)
      - 'explained_variance': (k,)
      - 'explained_variance_ratio': (k,)
    """
    raise NotImplementedError("Implement fit_pca_svd")


def transform_pca(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    """Project X into the k-dimensional principal subspace."""
    raise NotImplementedError("Implement transform_pca")


def inverse_transform_pca(Z: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    """Reconstruct original feature space from principal coordinates Z."""
    raise NotImplementedError("Implement inverse_transform_pca")


def optimal_rank_k_approximation(A: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Return (A_k, frobenius_error) where A_k is the optimal rank-k approximation of A."""
    raise NotImplementedError("Implement optimal_rank_k_approximation")
