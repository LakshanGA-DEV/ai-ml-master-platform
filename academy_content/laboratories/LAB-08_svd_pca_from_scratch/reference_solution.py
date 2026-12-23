"""Reference solution for LAB-08: SVD & PCA from Scratch."""
from __future__ import annotations
from typing import Any
import numpy as np


def fit_pca_svd(X: np.ndarray, n_components: int) -> dict[str, Any]:
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if not (1 <= n_components <= min(n, d)):
        raise ValueError("n_components must satisfy 1 <= n_components <= min(n, d).")
    mean = np.mean(X, axis=0)
    Xc = X - mean
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    # Deterministic sign convention: largest absolute entry in each row of Vt is positive
    max_abs_idx = np.argmax(np.abs(Vt), axis=1)
    signs = np.sign(Vt[np.arange(Vt.shape[0]), max_abs_idx])
    signs[signs == 0] = 1.0
    Vt = Vt * signs[:, None]

    explained_var_all = (s ** 2) / (n - 1)
    total_var = float(np.sum(explained_var_all))
    evr_all = explained_var_all / total_var if total_var > 0 else np.zeros_like(explained_var_all)

    return {
        "mean": mean,
        "components": Vt[:n_components],
        "singular_values": s[:n_components],
        "explained_variance": explained_var_all[:n_components],
        "explained_variance_ratio": evr_all[:n_components],
    }


def transform_pca(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    Xc = np.asarray(X, dtype=float) - model["mean"]
    return Xc @ model["components"].T


def inverse_transform_pca(Z: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    return np.asarray(Z, dtype=float) @ model["components"] + model["mean"]


def optimal_rank_k_approximation(A: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    A = np.asarray(A, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
    err = float(np.linalg.norm(A - A_k, ord="fro"))
    return A_k, err
