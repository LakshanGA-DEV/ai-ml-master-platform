"""Starter code for LAB-18: Gradient Boosting from Scratch."""
from __future__ import annotations
import numpy as np

class GradientBoostingScratch:
    def __init__(self, n_estimators: int = 60, learning_rate: float = 0.1, loss: str = "mse", alpha: float = 0.5):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss
        self.alpha = alpha

    def fit(self, X, y, X_val=None, y_val=None, patience: int | None = None):
        raise NotImplementedError("Implement GradientBoostingScratch.fit")

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError("Implement GradientBoostingScratch.predict")
