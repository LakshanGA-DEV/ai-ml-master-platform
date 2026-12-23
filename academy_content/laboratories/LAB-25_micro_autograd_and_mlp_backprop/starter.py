"""Starter code for LAB-25: Micro Autograd & Float64 Gradcheck."""
from __future__ import annotations
import numpy as np

def unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    raise NotImplementedError("Implement unbroadcast")

class Tensor:
    def __init__(self, data, _children=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)

    def __add__(self, other):
        raise NotImplementedError("Implement Tensor.__add__")

    def __matmul__(self, other):
        raise NotImplementedError("Implement Tensor.__matmul__")

    def relu(self):
        raise NotImplementedError("Implement Tensor.relu")

    def sum(self):
        raise NotImplementedError("Implement Tensor.sum")

    def backward(self):
        raise NotImplementedError("Implement Tensor.backward")

def central_diff_gradcheck(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    raise NotImplementedError("Implement central_diff_gradcheck")
