# LAB-08: SVD & Principal Component Analysis from Scratch

**Topics Covered:** `X022` (Singular Value Decomposition), `X023` (Low-Rank Approximation & Eckart-Young-Mirsky), `E014` (NumPy Linear Algebra)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Implement centered SVD-based PCA with deterministic sign canonicalization (largest-magnitude element per component positive).
2. Verify component orthonormality, explained variance ratios, and exact reconstruction.
3. Implement optimal rank-$k$ matrix approximation and verify the Eckart-Young-Mirsky Frobenius error identity $\|A - A_k\|_F^2 = \sum_{i>k} \sigma_i^2$.

## Files
- `data_generator.py`: Correlated low-rank-plus-noise synthetic data matrix.
- `starter.py`: Stub functions for you to implement.
- `reference_solution.py`: Verified reference implementation.
- `test_lab.py`: Automated unit tests checking orthonormality, sign determinism, variance ratios, and Eckart-Young-Mirsky error.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```
