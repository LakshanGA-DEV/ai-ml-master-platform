"""Starter code for LAB-17: Random Forest & OOB Decorrelation."""
from __future__ import annotations
import numpy as np

class RandomForestRegressorScratch:
    def __init__(self, n_estimators: int = 25, max_depth: int = 5, max_features: int | None = None, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.oob_mse_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        raise NotImplementedError("Implement RandomForestRegressorScratch.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement RandomForestRegressorScratch.predict")

def mean_pairwise_tree_corr(forest: RandomForestRegressorScratch, X: np.ndarray) -> float:
    raise NotImplementedError("Implement mean_pairwise_tree_corr")
