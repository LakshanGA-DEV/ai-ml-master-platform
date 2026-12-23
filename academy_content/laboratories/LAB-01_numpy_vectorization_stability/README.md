# LAB-01: NumPy Vectorization, Broadcasting & Numerical Stability
- **Lab ID**: `LAB-01` | **Topics**: `E014`, `X014`, `X018` | **Compute**: `cpu_only` (~25 min)
- **Prerequisites**: `E003`, `E014`

## Objectives
1. Implement numerically stable `log_sum_exp` and `stable_softmax` for arbitrary 2D logit batches without float64 overflow.
2. Implement vectorized pairwise squared Euclidean distance `pairwise_sq_dists(A, B)` without Python loops.
3. Verify shape safety and numerical equivalence against naive reference formulas.

## Tasks
Complete the three functions in `starter.py` and run:
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
```
Reference verification: `python3 -m unittest test_lab.py -v`.

## Extension Challenges
- Generalize `stable_softmax` to accept an arbitrary `axis` argument and test on 3D attention tensors `(B, T, T)`.
- Benchmark your vectorized `pairwise_sq_dists` against a double Python loop on `(300, 64)` matrices.
