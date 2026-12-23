"""Student starter scaffold for LAB-13."""
import numpy as np

def bce_loss_and_grad(X: np.ndarray, y: np.ndarray, w0: float, w: np.ndarray, l2_reg: float):
    """Return (loss, grad_w0, grad_w) for L2-regularized binary cross-entropy (w0 unpenalized)."""
    raise NotImplementedError("Implement numerically stable BCE loss and analytical gradient.")

def fit_logistic_gd(X: np.ndarray, y: np.ndarray, l2_reg: float = 1.0, lr: float = 0.2, steps: int = 300):
    """Fit L2 logistic regression via gradient descent; return (w0, w)."""
    raise NotImplementedError("Implement gradient descent loop.")
