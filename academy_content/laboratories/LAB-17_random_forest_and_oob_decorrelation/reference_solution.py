"""Reference solution for LAB-17: Random Forest & OOB Decorrelation."""
from __future__ import annotations
import numpy as np

class _Node:
    __slots__ = ("feat", "thresh", "left", "right", "value")
    def __init__(self, feat=None, thresh=None, left=None, right=None, value=None):
        self.feat, self.thresh, self.left, self.right, self.value = feat, thresh, left, right, value

class RegTree:
    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 3, max_features: int | None = None, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.root = None

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or np.var(y) < 1e-10:
            return _Node(value=float(np.mean(y)))
        n, d = X.shape
        k = d if self.max_features is None else min(d, self.max_features)
        feats = self.rng.choice(d, size=k, replace=False)
        best_score, best_feat, best_thr = np.inf, None, None
        for f in feats:
            vals = np.quantile(X[:, f], [0.2, 0.4, 0.6, 0.8])
            for thr in np.unique(vals):
                lm = X[:, f] <= thr
                nl = int(lm.sum())
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                score = nl * np.var(y[lm]) + nr * np.var(y[~lm])
                if score < best_score:
                    best_score, best_feat, best_thr = score, int(f), float(thr)
        if best_feat is None:
            return _Node(value=float(np.mean(y)))
        lm = X[:, best_feat] <= best_thr
        return _Node(
            feat=best_feat,
            thresh=best_thr,
            left=self._build(X[lm], y[lm], depth + 1),
            right=self._build(X[~lm], y[~lm], depth + 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.root = self._build(X, y, 0)
        return self

    def _pred_one(self, row: np.ndarray, node: _Node) -> float:
        while node.value is None:
            node = node.left if row[node.feat] <= node.thresh else node.right
        return node.value

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._pred_one(r, self.root) for r in X], dtype=np.float64)

class RandomForestRegressorScratch:
    def __init__(self, n_estimators: int = 25, max_depth: int = 5, max_features: int | None = None, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.trees_: list[RegTree] = []
        self.oob_mse_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        n = len(y)
        oob_sum = np.zeros(n, dtype=np.float64)
        oob_cnt = np.zeros(n, dtype=np.int64)
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            in_bag = np.zeros(n, dtype=bool)
            in_bag[idx] = True
            oob_mask = ~in_bag
            tree = RegTree(max_depth=self.max_depth, max_features=self.max_features, rng=rng).fit(X[idx], y[idx])
            self.trees_.append(tree)
            if np.any(oob_mask):
                oob_sum[oob_mask] += tree.predict(X[oob_mask])
                oob_cnt[oob_mask] += 1
        valid = oob_cnt > 0
        self.oob_mse_ = float(np.mean((y[valid] - oob_sum[valid] / oob_cnt[valid]) ** 2))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.array([t.predict(X) for t in self.trees_])
        return np.mean(preds, axis=0)

def mean_pairwise_tree_corr(forest: RandomForestRegressorScratch, X: np.ndarray) -> float:
    preds = np.array([t.predict(X) for t in forest.trees_])
    corr = np.corrcoef(preds)
    m = len(forest.trees_)
    upper = corr[np.triu_indices(m, k=1)]
    return float(np.nanmean(upper))
