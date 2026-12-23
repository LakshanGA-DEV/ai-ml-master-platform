# LAB-16: CART Decision Tree Classifier from Scratch

**Topics Covered:** `E023` (Trees & Recursive Partitioning), `M037` (Decision Trees & Impurity Splitting), `X069` (Information & Gini Impurity Measures)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Compute exact multi-class Gini impurity $G(y) = 1 - \sum_c p_c^2$.
2. Implement exact best-split search over all features and midpoint thresholds while respecting `min_samples_leaf`.
3. Build a recursive `DecisionTreeClassifierCART` supporting `max_depth`, `min_samples_split`, and `min_samples_leaf`.

## Files
- `data_generator.py`: Deterministic non-linear 2D quadrant (XOR-like) binary classification dataset.
- `starter.py`: Stub functions and class for you to implement.
- `reference_solution.py`: Verified reference implementation.
- `test_lab.py`: Automated unit tests checking Gini impurity, best split search, depth-0 stump, leaf constraints, and non-linear XOR accuracy.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```
