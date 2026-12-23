"""Reference solution for LAB-16: CART Decision Tree Classifier from Scratch."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    y = np.asarray(y)
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    return float(1.0 - np.sum(probs ** 2))


def best_split(
    X: np.ndarray, y: np.ndarray, min_samples_leaf: int = 1
) -> tuple[int | None, float | None, float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, d = X.shape
    parent_gini = gini_impurity(y)
    if parent_gini == 0.0 or n < 2 * min_samples_leaf:
        return None, None, 0.0

    best_feat: int | None = None
    best_thresh: float | None = None
    best_gain = 0.0

    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) < 2:
            continue
        thresholds = 0.5 * (vals[:-1] + vals[1:])
        col = X[:, feat]
        for thresh in thresholds:
            left_mask = col <= thresh
            n_left = int(np.sum(left_mask))
            n_right = n - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            g_left = gini_impurity(y[left_mask])
            g_right = gini_impurity(y[~left_mask])
            weighted_gini = (n_left * g_left + n_right * g_right) / n
            gain = parent_gini - weighted_gini
            if gain > best_gain:
                best_gain = float(gain)
                best_feat = feat
                best_thresh = float(thresh)

    return best_feat, best_thresh, best_gain


@dataclass
class _Node:
    prediction: int
    feature: int | None = None
    threshold: float | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None


class DecisionTreeClassifierCART:
    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root: _Node | None = None

    @staticmethod
    def _majority_class(y: np.ndarray) -> int:
        vals, counts = np.unique(y, return_counts=True)
        return int(vals[int(np.argmax(counts))])

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        pred = self._majority_class(y)
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or gini_impurity(y) == 0.0
        ):
            return _Node(prediction=pred)

        feat, thresh, gain = best_split(X, y, min_samples_leaf=self.min_samples_leaf)
        if feat is None or thresh is None or gain <= 0.0:
            return _Node(prediction=pred)

        left_mask = X[:, feat] <= thresh
        left = self._build(X[left_mask], y[left_mask], depth + 1)
        right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return _Node(
            prediction=pred,
            feature=feat,
            threshold=thresh,
            left=left,
            right=right,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifierCART":
        self.root = self._build(np.asarray(X, dtype=float), np.asarray(y, dtype=int), 0)
        return self

    def _predict_one(self, row: np.ndarray) -> int:
        node = self.root
        assert node is not None, "Model must be fitted before calling predict."
        while node.feature is not None and node.threshold is not None:
            if row[node.feature] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node.prediction

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row) for row in X], dtype=int)
