"""Starter template for LAB-16: CART Decision Tree Classifier from Scratch."""
from __future__ import annotations
import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    """Compute exact Gini impurity 1 - sum(p_c^2). Return 0.0 for empty y."""
    raise NotImplementedError("Implement gini_impurity")


def best_split(
    X: np.ndarray, y: np.ndarray, min_samples_leaf: int = 1
) -> tuple[int | None, float | None, float]:
    """Return (best_feature_idx, best_threshold, best_impurity_gain)."""
    raise NotImplementedError("Implement best_split")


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
        self.root = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifierCART":
        raise NotImplementedError("Implement DecisionTreeClassifierCART.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement DecisionTreeClassifierCART.predict")
