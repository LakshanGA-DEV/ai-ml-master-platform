# LAB-09: Information Theory — Entropy, Cross-Entropy, KL & Stable Log-Loss

**Topics Covered:** `X069` (Entropy), `X070` (Cross-Entropy), `X071` (KL Divergence)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Compute Shannon entropy safely with exact `0 log 0 = 0` handling.
2. Verify $H(P, Q) = H(P) + D_{\text{KL}}(P \| Q)$ and KL non-negativity/asymmetry.
3. Implement numerically stable batch cross-entropy from raw logits using log-sum-exp.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`X069`, `X070`, `X071`

## Guided Conceptual Explanation
Shannon entropy $H(P) = -\sum p_i \log p_i$ measures intrinsic uncertainty with convention $0\log 0 = 0$. Cross-entropy decomposes identically as $H(P, Q) = H(P) + D_{\text{KL}}(P \| Q)$, proving that minimizing cross-entropy minimizes forward KL divergence. In neural networks, computing cross-entropy from raw logits via shifted `log_softmax` eliminates both `exp` overflow and `log(0)` underflow.

## Expected Outputs & Verification
- `shannon_entropy([1, 0, 0], 'bits') == 0.0`; `shannon_entropy([0.5, 0.25, 0.125, 0.125], 'bits') == 1.75`.
- `H(P, Q) == H(P) + D_KL(P || Q)` to `1e-12`, and `D_KL(P || Q_asym) != D_KL(Q_asym || P)`.
- `stable_cross_entropy_from_logits` stays finite on logits around `+1000` and `-500`.

## Additional Exercises & Debugging Challenges
1. Implement symmetric Jensen-Shannon divergence $JSD(P, Q) = \frac{1}{2}D_{\text{KL}}(P\|M) + \frac{1}{2}D_{\text{KL}}(Q\|M)$ and verify $0 \le JSD \le \ln 2$.
2. Check what happens to naive `-np.log(np.exp(z)/np.sum(np.exp(z)))` on logits `[1000, 1002, 999]`.
3. Debugging challenge: verify `kl_divergence` returns `+inf` (not `nan`) when `q[i] == 0` where `p[i] > 0`.
