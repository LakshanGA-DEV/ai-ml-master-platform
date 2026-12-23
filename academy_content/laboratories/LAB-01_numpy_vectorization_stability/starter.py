"""Student starter scaffold for LAB-01."""
import numpy as np

def log_sum_exp(logits: np.ndarray) -> np.ndarray:
    """Compute row-wise log(sum(exp(logits))) stably for 2D array (N, K) -> (N,)."""
    raise NotImplementedError("Implement max-shifted log-sum-exp along axis=1.")

def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute row-wise softmax stably for 2D array (N, K) -> (N, K)."""
    raise NotImplementedError("Implement stable row-wise softmax.")

def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute (N, M) matrix of squared Euclidean distances ||A_i - B_j||^2 without Python loops."""
    raise NotImplementedError("Implement vectorized pairwise squared distances.")
