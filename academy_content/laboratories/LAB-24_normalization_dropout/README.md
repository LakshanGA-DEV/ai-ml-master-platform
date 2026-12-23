# LAB-24 — Normalization and inverted dropout (CPU, standard library)

**Topics:** D021, D023, D027, D028. **Duration:** 75–110 minutes. No network, GPU, or paid APIs.

## Learning outcomes
1. Compute row-wise LayerNorm and feature-wise BatchNorm using the correct axis.
2. Distinguish training-time stochastic dropout from deterministic evaluation.
3. Detect leakage caused by statistics fitted on evaluation batches.

## Tasks
- Complete `layer_norm_rows`, where each row is normalized using its own mean and population variance.
- Complete `batch_norm_features`, where every feature column uses training-batch statistics. This lab does *not* implement running-stat inference; explain why this matters.
- Complete `inverted_dropout`: independent masks per element with probability `keep=1-p`, surviving activations scaled by `1/keep` during training, unchanged during evaluation.
- Explain the difference between the statistical axis of LayerNorm and BatchNorm. What happens with a constant input and epsilon=1e-5?

## Run locally
`python3 -m unittest test_lab.py -v` runs tests against `reference_solution.py`.
`LAB_TEST_TARGET=starter python3 -m unittest test_lab.py` must fail until you complete the TODOs.

## Debugging exercise
Change from row-wise to column-wise normalization and identify the failing assertion. A pass on the reference implementation is not proof that a model will generalize to unseen data.

