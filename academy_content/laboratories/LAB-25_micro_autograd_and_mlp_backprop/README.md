# LAB-25: Micro Autograd Engine, Unbroadcast VJP & Float64 Gradcheck

**Topics:** D011, D012, X079 | **Compute Tier:** `cpu_only`

## Objectives
- Implement a lightweight NumPy reverse-mode `Tensor` autograd node supporting `+`, `*`, `@`, `relu`, and `sum` with explicit unbroadcasting VJP.
- Verify analytical gradients against `float64` central-difference finite differences (`rel_err < 1e-6`).
- Train a 2-layer MLP on a 2D nonlinear classification task using your reverse-mode engine.

## Tasks
1. Complete `unbroadcast(grad, shape)` and `Tensor` (`__add__`, `__mul__`, `__matmul__`, `relu`, `sum`, `backward`) in `starter.py`.
2. Complete `central_diff_gradcheck(fn, x, eps=1e-6)`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Add numerically stable `log_softmax` and cross-entropy loss nodes and verify them with `central_diff_gradcheck`.
