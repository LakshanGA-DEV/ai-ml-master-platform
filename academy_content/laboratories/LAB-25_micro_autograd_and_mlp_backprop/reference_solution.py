"""Reference solution for LAB-25: Micro Autograd & Float64 Gradcheck."""
from __future__ import annotations
import numpy as np

def unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    g = np.asarray(grad, dtype=np.float64)
    while g.ndim > len(target_shape):
        g = g.sum(axis=0)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g

class Tensor:
    def __init__(self, data, _children=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))
        def _bw():
            self.grad += unbroadcast(out.grad, self.data.shape)
            other.grad += unbroadcast(out.grad, other.data.shape)
        out._backward = _bw
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))
        def _bw():
            self.grad += unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += unbroadcast(self.data * out.grad, other.data.shape)
        out._backward = _bw
        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, (self, other))
        def _bw():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _bw
        return out

    def relu(self):
        out = Tensor(np.maximum(0.0, self.data), (self,))
        def _bw():
            self.grad += (self.data > 0.0).astype(np.float64) * out.grad
        out._backward = _bw
        return out

    def sum(self):
        out = Tensor(np.sum(self.data), (self,))
        def _bw():
            self.grad += np.ones_like(self.data) * out.grad
        out._backward = _bw
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for ch in v._prev:
                    build(ch)
                topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

def central_diff_gradcheck(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        grad[idx] = (fn(xp) - fn(xm)) / (2.0 * eps)
        it.iternext()
    return grad
