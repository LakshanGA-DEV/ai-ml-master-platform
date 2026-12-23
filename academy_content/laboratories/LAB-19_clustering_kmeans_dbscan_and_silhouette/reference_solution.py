"""Reference solution for LAB-19: k-Means++, DBSCAN & Silhouette."""
from __future__ import annotations
import numpy as np

def kmeans_pp(X: np.ndarray, k: int, max_iter: int = 100, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(X)
    centroids = [X[rng.integers(0, n)].copy()]
    for _ in range(1, k):
        d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=0)
        probs = d2 / np.sum(d2)
        centroids.append(X[rng.choice(n, p=probs)].copy())
    C = np.array(centroids)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        dists = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                C[j] = X[mask].mean(axis=0)
    return C, labels

def dbscan(X: np.ndarray, eps: float, min_samples: int = 5) -> np.ndarray:
    n = len(X)
    dist_mat = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))
    labels = np.full(n, -2, dtype=np.int64)  # -2 = unvisited, -1 = noise
    cid = 0
    for i in range(n):
        if labels[i] != -2:
            continue
        nbrs = list(np.where(dist_mat[i] <= eps)[0])
        if len(nbrs) < min_samples:
            labels[i] = -1
            continue
        labels[i] = cid
        queue = list(nbrs)
        idx = 0
        while idx < len(queue):
            q = queue[idx]
            idx += 1
            if labels[q] == -1:
                labels[q] = cid
            if labels[q] != -2:
                continue
            labels[q] = cid
            q_nbrs = np.where(dist_mat[q] <= eps)[0]
            if len(q_nbrs) >= min_samples:
                queue.extend(int(u) for u in q_nbrs if labels[u] in (-2, -1))
        cid += 1
    return labels

def silhouette_score_scratch(X: np.ndarray, labels: np.ndarray) -> float:
    dist_mat = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))
    uniq = [c for c in np.unique(labels) if c >= 0]
    scores = []
    for i in range(len(X)):
        ci = labels[i]
        if ci < 0:
            continue
        same = (labels == ci)
        a_i = float(np.sum(dist_mat[i, same]) / max(same.sum() - 1, 1)) if same.sum() > 1 else 0.0
        b_i = min(float(np.mean(dist_mat[i, labels == cj])) for cj in uniq if cj != ci)
        scores.append((b_i - a_i) / max(a_i, b_i, 1e-12))
    return float(np.mean(scores))
