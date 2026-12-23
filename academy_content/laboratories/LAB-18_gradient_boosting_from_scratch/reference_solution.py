"""Reference solution for LAB-18: Gradient Boosting from Scratch."""
from __future__ import annotations
import numpy as np

class _Stump:
    def __init__(self):
        self.feat = 0; self.thr = 0.0; self.lval = 0.0; self.rval = 0.0

    def fit(self, X: np.ndarray, target: np.ndarray):
        n, d = X.shape
        best_err = np.inf
        for f in range(d):
            for thr in np.unique(np.quantile(X[:, f], np.linspace(0.1, 0.9, 9))):
                lm = X[:, f] <= thr
                if lm.sum() < 2 or (~lm).sum() < 2:
                    continue
                lv, rv = float(np.mean(target[lm])), float(np.mean(target[~lm]))
                err = float(np.sum((target[lm] - lv) ** 2) + np.sum((target[~lm] - rv) ** 2))
                if err < best_err:
                    best_err, self.feat, self.thr, self.lval, self.rval = err, f, float(thr), lv, rv
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, self.feat] <= self.thr, self.lval, self.rval)

def _pinball(y: np.ndarray, pred: np.ndarray, alpha: float) -> float:
    r = y - pred
    return float(np.mean(np.maximum(alpha * r, (alpha - 1.0) * r)))

class GradientBoostingScratch:
    def __init__(self, n_estimators: int = 60, learning_rate: float = 0.1, loss: str = "mse", alpha: float = 0.5):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss
        self.alpha = alpha
        self.init_val_ = 0.0
        self.stumps_: list[_Stump] = []
        self.train_losses_: list[float] = []
        self.best_iteration_ = 0

    def _eval_loss(self, y: np.ndarray, pred: np.ndarray) -> float:
        if self.loss == "mse":
            return float(np.mean((y - pred) ** 2))
        return _pinball(y, pred, self.alpha)

    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None, patience: int | None = None):
        self.init_val_ = float(np.mean(y)) if self.loss == "mse" else float(np.quantile(y, self.alpha))
        pred = np.full(len(y), self.init_val_, dtype=np.float64)
        val_pred = np.full(len(y_val), self.init_val_, dtype=np.float64) if X_val is not None else None
        self.stumps_, self.train_losses_ = [], []
        best_val, wait = np.inf, 0
        self.best_iteration_ = 0

        for m in range(1, self.n_estimators + 1):
            if self.loss == "mse":
                neg_grad = y - pred
            else:
                neg_grad = np.where(y >= pred, self.alpha, self.alpha - 1.0)
            stump = _Stump().fit(X, neg_grad)
            # For quantile loss, set leaf values to exact quantile of residuals
            if self.loss == "quantile":
                lm = X[:, stump.feat] <= stump.thr
                stump.lval = float(np.quantile((y - pred)[lm], self.alpha))
                stump.rval = float(np.quantile((y - pred)[~lm], self.alpha))
            pred = pred + self.learning_rate * stump.predict(X)
            self.stumps_.append(stump)
            self.train_losses_.append(self._eval_loss(y, pred))

            if X_val is not None and y_val is not None:
                val_pred = val_pred + self.learning_rate * stump.predict(X_val)
                vl = self._eval_loss(y_val, val_pred)
                if vl < best_val - 1e-6:
                    best_val = vl
                    self.best_iteration_ = m
                    wait = 0
                else:
                    wait += 1
                    if patience is not None and wait >= patience:
                        self.stumps_ = self.stumps_[: self.best_iteration_]
                        break
            else:
                self.best_iteration_ = m
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.full(len(X), self.init_val_, dtype=np.float64)
        for s in self.stumps_:
            pred = pred + self.learning_rate * s.predict(X)
        return pred
