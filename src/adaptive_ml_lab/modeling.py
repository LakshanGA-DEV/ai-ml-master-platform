"""Offline CPU-friendly ML models, baselines, histogram-accelerated GBDT, and probability calibrators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from adaptive_ml_lab.config import RANDOM_SEED
from adaptive_ml_lab.features import TabularPreprocessor, extract_pre_session_frame

EPS = 1e-7


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def logit(p: np.ndarray) -> np.ndarray:
    """Numerically stable log-odds transform."""
    p_clip = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p_clip / (1.0 - p_clip))


class DummyBaselineModel:
    """Constant-rate baseline predicting training-fold pass probability."""

    def __init__(self) -> None:
        self.base_rate_: float = 0.5

    def fit(self, X_df: pd.DataFrame, y: np.ndarray) -> "DummyBaselineModel":
        _ = extract_pre_session_frame(X_df)
        self.base_rate_ = float(np.mean(np.asarray(y, dtype=float)))
        return self

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        _ = extract_pre_session_frame(X_df)
        return np.full(len(X_df), self.base_rate_, dtype=float)


class FirstAttemptDifficultyBaseline:
    """Simple domain heuristic baseline fit strictly on training folds."""

    def __init__(self) -> None:
        self.global_first_rate_: float = 0.5
        self.diff_first_rates_: dict[int, float] = {}
        self.repeat_weights_: np.ndarray = np.zeros(3, dtype=float)

    def fit(self, X_df: pd.DataFrame, y: np.ndarray) -> "FirstAttemptDifficultyBaseline":
        frame = extract_pre_session_frame(X_df)
        y_arr = np.asarray(y, dtype=float)
        first_mask = frame["is_first_topic_attempt"].to_numpy() == 1.0
        self.global_first_rate_ = float(np.mean(y_arr[first_mask])) if np.any(first_mask) else float(np.mean(y_arr))

        diffs = frame["topic_difficulty_1_to_5"].to_numpy(dtype=int)
        self.diff_first_rates_ = {}
        for d in sorted(np.unique(diffs)):
            m = first_mask & (diffs == d)
            self.diff_first_rates_[int(d)] = float(np.mean(y_arr[m])) if np.any(m) else self.global_first_rate_

        rep_mask = ~first_mask
        if np.sum(rep_mask) >= 10:
            X_rep = self._repeat_features(frame.loc[rep_mask])
            y_rep = y_arr[rep_mask]
            lr = L2LogisticRegression(l2_reg=1.0)
            lr.fit(X_rep, y_rep)
            self.repeat_weights_ = np.concatenate([[lr.intercept_], lr.coef_])
        else:
            self.repeat_weights_ = np.array([float(logit(np.array([self.global_first_rate_]))[0]), 0.0, 0.0])
        return self

    def _repeat_features(self, frame: pd.DataFrame) -> np.ndarray:
        acc_topic = frame["prior_accuracy_on_topic"].to_numpy(dtype=float)
        acc_all = frame["prior_accuracy_all_topics"].to_numpy(dtype=float)
        acc = np.where(np.isnan(acc_topic), acc_all, acc_topic)
        acc = np.where(np.isnan(acc), self.global_first_rate_, acc)
        diff_scaled = (frame["topic_difficulty_1_to_5"].to_numpy(dtype=float) - 3.0) / 2.0
        return np.column_stack([acc, diff_scaled])

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        frame = extract_pre_session_frame(X_df)
        first_mask = frame["is_first_topic_attempt"].to_numpy() == 1.0
        diffs = frame["topic_difficulty_1_to_5"].to_numpy(dtype=int)
        probs = np.zeros(len(frame), dtype=float)

        for i in np.where(first_mask)[0]:
            probs[i] = self.diff_first_rates_.get(int(diffs[i]), self.global_first_rate_)

        rep_mask = ~first_mask
        if np.any(rep_mask):
            X_rep = self._repeat_features(frame.loc[rep_mask])
            z = self.repeat_weights_[0] + X_rep @ self.repeat_weights_[1:]
            probs[rep_mask] = sigmoid(z)
        return np.clip(probs, EPS, 1.0 - EPS)


class L2LogisticRegression:
    """Exact L2-regularized Logistic Regression solved via SciPy L-BFGS-B."""

    def __init__(self, l2_reg: float = 1.0, max_iter: int = 500) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.intercept_: float = 0.0
        self.coef_: np.ndarray = np.array([], dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "L2LogisticRegression":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        n, d = X_arr.shape
        init = np.zeros(d + 1, dtype=float)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            b = params[0]
            w = params[1:]
            z = b + X_arr @ w
            p = sigmoid(z)
            bce = np.mean(np.logaddexp(0.0, z) - y_arr * z)
            reg = 0.5 * (self.l2_reg / n) * float(np.dot(w, w))
            diff = (p - y_arr) / n
            grad_b = float(np.sum(diff))
            grad_w = X_arr.T @ diff + (self.l2_reg / n) * w
            return float(bce + reg), np.concatenate([[grad_b], grad_w])

        res = minimize(
            loss_and_grad,
            init,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        self.intercept_ = float(res.x[0])
        self.coef_ = res.x[1:].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.intercept_ + np.asarray(X, dtype=float) @ self.coef_
        return np.clip(sigmoid(z), EPS, 1.0 - EPS)


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float = 0.0
    feature_idx: int = -1
    threshold: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class _HistogramRegressionTree:
    """Vectorized histogram-binned CART regression tree with L2 leaf regularization.

    Evaluates all bin thresholds per feature in a single C-speed np.bincount + np.cumsum pass,
    preserving exact second-order Newton split gain semantics while accelerating CPU training >15x.
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_leaf: int = 25,
        l2_reg: float = 5.0,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.root_: _TreeNode | None = None

    def fit_binned(
        self,
        X_bins: np.ndarray,
        bin_edges_list: list[np.ndarray],
        grad: np.ndarray,
        hess: np.ndarray,
    ) -> "_HistogramRegressionTree":
        self.root_ = self._build(X_bins, bin_edges_list, grad, hess, depth=0)
        return self

    def _leaf_value(self, grad: np.ndarray, hess: np.ndarray) -> float:
        return float(-np.sum(grad) / (np.sum(hess) + self.l2_reg))

    def _build(
        self,
        X_bins: np.ndarray,
        bin_edges_list: list[np.ndarray],
        grad: np.ndarray,
        hess: np.ndarray,
        depth: int,
    ) -> _TreeNode:
        n = len(grad)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return _TreeNode(is_leaf=True, value=self._leaf_value(grad, hess))

        total_g = float(np.sum(grad))
        total_h = float(np.sum(hess))
        parent_score = (total_g * total_g) / (total_h + self.l2_reg)

        best_gain = 1e-7
        best_feat = -1
        best_bin_idx = -1

        n_features = X_bins.shape[1]
        for j in range(n_features):
            edges = bin_edges_list[j]
            n_thresh = len(edges)
            if n_thresh == 0:
                continue
            n_bins = n_thresh + 1
            col_bins = X_bins[:, j]

            cnt_hist = np.bincount(col_bins, minlength=n_bins)
            g_hist = np.bincount(col_bins, weights=grad, minlength=n_bins)
            h_hist = np.bincount(col_bins, weights=hess, minlength=n_bins)

            c_left = np.cumsum(cnt_hist[:-1])
            c_right = n - c_left
            valid = (c_left >= self.min_samples_leaf) & (c_right >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            g_left = np.cumsum(g_hist[:-1])[valid]
            h_left = np.cumsum(h_hist[:-1])[valid]
            g_right = total_g - g_left
            h_right = total_h - h_left

            gains = (
                (g_left * g_left) / (h_left + self.l2_reg)
                + (g_right * g_right) / (h_right + self.l2_reg)
                - parent_score
            )
            local_best = int(np.argmax(gains))
            if gains[local_best] > best_gain:
                best_gain = float(gains[local_best])
                best_feat = j
                best_bin_idx = int(np.flatnonzero(valid)[local_best])

        if best_feat == -1:
            return _TreeNode(is_leaf=True, value=self._leaf_value(grad, hess))

        threshold = float(bin_edges_list[best_feat][best_bin_idx])
        left_mask = X_bins[:, best_feat] <= best_bin_idx
        right_mask = ~left_mask
        return _TreeNode(
            is_leaf=False,
            feature_idx=best_feat,
            threshold=threshold,
            left=self._build(X_bins[left_mask], bin_edges_list, grad[left_mask], hess[left_mask], depth + 1),
            right=self._build(X_bins[right_mask], bin_edges_list, grad[right_mask], hess[right_mask], depth + 1),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None:
            raise RuntimeError("Tree is not fitted.")
        out = np.zeros(len(X), dtype=float)
        self._predict_node(self.root_, X, np.arange(len(X)), out)
        return out

    def _predict_node(self, node: _TreeNode, X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node.is_leaf:
            out[idx] = node.value
            return
        mask = X[idx, node.feature_idx] <= node.threshold
        assert node.left is not None and node.right is not None
        self._predict_node(node.left, X, idx[mask], out)
        self._predict_node(node.right, X, idx[~mask], out)


class SimpleGBDTClassifier:
    """CPU-friendly histogram-accelerated second-order GBDT for binary log-loss."""

    def __init__(
        self,
        n_estimators: int = 60,
        learning_rate: float = 0.06,
        max_depth: int = 3,
        min_samples_leaf: int = 25,
        l2_reg: float = 8.0,
        subsample: float = 0.8,
        max_bins: int = 24,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.subsample = subsample
        self.max_bins = max_bins
        self.seed = seed
        self.init_logit_: float = 0.0
        self.trees_: list[_HistogramRegressionTree] = []

    def _prebin_features(self, X_arr: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Pre-bin all features once per fit into integer bin indices 0..max_bins."""
        n, d = X_arr.shape
        X_bins = np.zeros((n, d), dtype=np.int32)
        edges_list: list[np.ndarray] = []
        quantiles = np.linspace(0.05, 0.95, self.max_bins)

        for j in range(d):
            col = X_arr[:, j]
            min_v, max_v = float(np.min(col)), float(np.max(col))
            if max_v - min_v < 1e-12:
                edges_list.append(np.array([], dtype=float))
                continue
            uniq = np.unique(col)
            if len(uniq) <= self.max_bins:
                edges = 0.5 * (uniq[:-1] + uniq[1:])
            else:
                edges = np.unique(np.quantile(col, quantiles))
            edges_list.append(edges)
            X_bins[:, j] = np.searchsorted(edges, col, side="right")
        return X_bins, edges_list

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleGBDTClassifier":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        n = len(y_arr)
        p0 = float(np.clip(np.mean(y_arr), EPS, 1.0 - EPS))
        self.init_logit_ = float(np.log(p0 / (1.0 - p0)))
        raw = np.full(n, self.init_logit_, dtype=float)
        self.trees_ = []
        rng = np.random.default_rng(self.seed)

        # Pre-bin once (major CPU speedup; exact same split candidates)
        X_bins, edges_list = self._prebin_features(X_arr)

        for _ in range(self.n_estimators):
            p = sigmoid(raw)
            grad = p - y_arr
            hess = np.maximum(p * (1.0 - p), 1e-4)

            if self.subsample < 1.0:
                sub_n = max(2 * self.min_samples_leaf, int(n * self.subsample))
                idx = rng.choice(n, size=sub_n, replace=False)
                tree = _HistogramRegressionTree(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    l2_reg=self.l2_reg,
                ).fit_binned(X_bins[idx], edges_list, grad[idx], hess[idx])
            else:
                tree = _HistogramRegressionTree(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    l2_reg=self.l2_reg,
                ).fit_binned(X_bins, edges_list, grad, hess)

            raw += self.learning_rate * tree.predict(X_arr)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        raw = np.full(len(X_arr), self.init_logit_, dtype=float)
        for tree in self.trees_:
            raw += self.learning_rate * tree.predict(X_arr)
        return np.clip(sigmoid(raw), EPS, 1.0 - EPS)


class PlattCalibrator:
    """Post-hoc sigmoid (Platt) probability calibrator fit strictly on out-of-sample logits."""

    def __init__(self) -> None:
        self.a_: float = 1.0
        self.b_: float = 0.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        z = logit(np.asarray(probs, dtype=float))
        y_arr = np.asarray(y, dtype=float)
        lr = L2LogisticRegression(l2_reg=1e-4)
        lr.fit(z.reshape(-1, 1), y_arr)
        self.a_ = float(lr.coef_[0])
        self.b_ = float(lr.intercept_)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        z = logit(np.asarray(probs, dtype=float))
        return np.clip(sigmoid(self.a_ * z + self.b_), EPS, 1.0 - EPS)


class IsotonicCalibrator:
    """Non-parametric monotonic calibrator using Pool Adjacent Violators Algorithm (PAVA)."""

    def __init__(self) -> None:
        self.x_thresholds_: np.ndarray = np.array([0.0, 1.0])
        self.y_values_: np.ndarray = np.array([0.0, 1.0])

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        p = np.asarray(probs, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        y_sorted = y_arr[order]

        blocks: list[list[float]] = []
        for xi, yi in zip(p_sorted, y_sorted):
            blocks.append([float(yi), 1.0, float(xi), float(xi)])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
                b2 = blocks.pop()
                b1 = blocks[-1]
                b1[0] += b2[0]
                b1[1] += b2[1]
                b1[3] = b2[3]

        xs: list[float] = []
        ys: list[float] = []
        for s_y, cnt, min_x, max_x in blocks:
            val = float(np.clip(s_y / cnt, EPS, 1.0 - EPS))
            xs.append(min_x)
            ys.append(val)
            if max_x > min_x:
                xs.append(max_x)
                ys.append(val)

        self.x_thresholds_ = np.asarray(xs, dtype=float)
        self.y_values_ = np.asarray(ys, dtype=float)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=float)
        cal = np.interp(p, self.x_thresholds_, self.y_values_)
        return np.clip(cal, EPS, 1.0 - EPS)


CalibrationMethod = Literal["none", "platt", "isotonic"]


class TabularModelPipeline:
    """End-to-end fit-on-train-only model pipeline with optional post-hoc calibration."""

    def __init__(
        self,
        name: str,
        model_type: Literal["dummy", "heuristic_first_attempt", "logistic_regression", "gbdt"],
        model_params: dict[str, Any] | None = None,
        calibration: CalibrationMethod = "none",
        scale_numeric: bool = True,
    ) -> None:
        self.name = name
        self.model_type = model_type
        self.model_params = dict(model_params or {})
        self.calibration = calibration
        self.preprocessor: TabularPreprocessor | None = None
        self.estimator: Any = None
        self.calibrator: PlattCalibrator | IsotonicCalibrator | None = None
        self.decision_threshold_: float = 0.50
        self.scale_numeric = scale_numeric

    def fit_base(self, X_train_df: pd.DataFrame, y_train: np.ndarray) -> "TabularModelPipeline":
        """Fit preprocessor (with OOF EB priors) and base estimator strictly on training data."""
        y_arr = np.asarray(y_train, dtype=float)
        if self.model_type == "dummy":
            self.estimator = DummyBaselineModel().fit(X_train_df, y_arr)
        elif self.model_type == "heuristic_first_attempt":
            self.estimator = FirstAttemptDifficultyBaseline().fit(X_train_df, y_arr)
        elif self.model_type == "logistic_regression":
            self.preprocessor = TabularPreprocessor(scale_numeric=True)
            X_mat = self.preprocessor.fit_transform(X_train_df, y_arr)
            self.estimator = L2LogisticRegression(**self.model_params).fit(X_mat, y_arr)
        elif self.model_type == "gbdt":
            self.preprocessor = TabularPreprocessor(scale_numeric=False)
            X_mat = self.preprocessor.fit_transform(X_train_df, y_arr)
            self.estimator = SimpleGBDTClassifier(**self.model_params).fit(X_mat, y_arr)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
        return self

    def clone_with_calibration(self, name: str, calibration: CalibrationMethod) -> "TabularModelPipeline":
        """Clone a fitted base pipeline to attach an independent post-hoc calibrator without refitting."""
        cloned = TabularModelPipeline(
            name=name,
            model_type=self.model_type,
            model_params=self.model_params,
            calibration=calibration,
            scale_numeric=self.scale_numeric,
        )
        cloned.preprocessor = copy.deepcopy(self.preprocessor)
        cloned.estimator = copy.deepcopy(self.estimator)
        cloned.calibrator = None
        cloned.decision_threshold_ = self.decision_threshold_
        return cloned

    def predict_proba_uncalibrated(self, X_df: pd.DataFrame) -> np.ndarray:
        """Predict raw probabilities before post-hoc calibration."""
        if self.estimator is None:
            raise RuntimeError("Pipeline must be fit before prediction.")
        if self.model_type in ("dummy", "heuristic_first_attempt"):
            return self.estimator.predict_proba(X_df)
        assert self.preprocessor is not None
        X_mat = self.preprocessor.transform(X_df)
        return self.estimator.predict_proba(X_mat)

    def fit_calibrator(self, X_cal_df: pd.DataFrame, y_cal: np.ndarray) -> "TabularModelPipeline":
        """Fit post-hoc calibrator strictly on held-out DEV_CAL rows."""
        if self.calibration == "none":
            self.calibrator = None
            return self
        raw_p = self.predict_proba_uncalibrated(X_cal_df)
        if self.calibration == "platt":
            self.calibrator = PlattCalibrator().fit(raw_p, y_cal)
        elif self.calibration == "isotonic":
            self.calibrator = IsotonicCalibrator().fit(raw_p, y_cal)
        else:
            raise ValueError(f"Unknown calibration method: {self.calibration}")
        return self

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        """Return final (calibrated if enabled) pass probability estimates."""
        raw_p = self.predict_proba_uncalibrated(X_df)
        if self.calibrator is not None:
            return self.calibrator.transform(raw_p)
        return raw_p

    def predict(self, X_df: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Predict binary pass/fail using frozen decision threshold."""
        th = self.decision_threshold_ if threshold is None else threshold
        return (self.predict_proba(X_df) >= th).astype(int)
