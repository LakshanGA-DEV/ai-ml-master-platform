# LAB-28 — Diagnosing exploding and vanishing gradients

**Topics:** D022, D024, D027, D028, D039. **Duration:** 75–110 minutes. CPU-only standard library.

## Objectives
- Calculate the derivative of a scalar chain `f(x)=product(weights)*x`.
- Demonstrate vanishing/exploding gradients as layer count changes.
- Clip a gradient vector by global L2 norm without changing its direction.
- Compare an analytical gradient against central finite differences at smooth points.

## Guidance
The implementation deliberately uses scalar linear chains to isolate one mathematical phenomenon; realistic networks include activations, normalization and residual paths. Clipping cannot fix bad learning rates, label corruption, or train/test leakage.

## Tasks
Implement the three TODOs. Explain why a chain of ten weights of 0.5 has derivative 0.5^10 but a chain of ten weights of 2 has derivative 2^10. Why is this only an illustration, not a universal explanation of vanishing gradients in all networks?

## Commands
`python3 -m unittest test_lab.py -v`; for the student scaffold set `LAB_TEST_TARGET=starter`.

