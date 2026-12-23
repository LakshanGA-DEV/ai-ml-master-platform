# Adaptive ML Lab — Solutions & Misconception Corrections

> **Work through the exercises in `docs/LEARNING_GUIDE.md` before checking these solutions.**

## Solution 1 (Same-Timestamp Leakage)
If a batch telemetry job logs two sessions for learner `L1` with the exact same timestamp (`2026-06-01 10:00:00`) — prerequisite `M009` and dependent `M003` — using `<=` allows `M003` to incorporate `M009`'s outcome from the same batch (or even its own outcome if not excluded). `compute_strictly_prior_features()` processes events in timestamp blocks, querying running counts strictly *before* updating them for that timestamp block. `test_strictly_prior_prereq_accuracy_no_same_timestamp_leakage` explicitly verifies that `E2` receives `NaN` while next-day `E3` receives `1.0`.

## Solution 2 (Temporal CV vs. Grouped CV)
- **Expanding-window temporal CV** tests whether a model trained on earlier weeks generalizes to *later weeks* (exposing within-cohort difficulty progression and recency drift).
- **Grouped-by-learner CV** tests whether a model trained on ~33 learners generalizes to ~9 *completely unseen learners* (exposing overfitting to learner-specific idiosyncrasies).
Running both inside `DEV_SPRING` ensures our hyperparameters generalize across *both* time and unseen learners before we ever touch `TEST_FINAL`.

## Solution 3 (Empirical-Bayes Prior & Leakage)
- **Leakage risk**: Computing `topic_eb_priors_` on all rows before `GroupKFold` leaks validation-fold labels $y_{\text{val}}$ into the imputed feature values of training and validation rows (target encoding leakage).
- **Calculation**: $\tilde{p}_0 = \frac{4 + 10(0.40)}{5 + 10} = \frac{8.0}{15} \approx 0.5333$ (shrunk strongly from the noisy raw rate `0.80` toward the `0.40` prior).

## Solution 3b (Shrunk learner ability)
$s = 1 - 0.411 = 0.589$ and $n = 1$, so ability is $0.589 / 6 \approx 0.098$. Dividing by $n$ alone would give $0.589$ after a single session, which treats one result as proof of skill.

## Solution 4 (Second-Order GBDT Leaf Step)
- For each sample, $g_i = \hat{p}_i - y_i$, so $g = [-0.5, -0.5, -0.5, +0.5] \implies G = \sum g_i = -1.0$.
- For each sample, $h_i = \hat{p}_i(1 - \hat{p}_i) = 0.25 \implies H = \sum h_i = 1.0$.
- Optimal leaf value: $w_L^* = -\frac{-1.0}{1.0 + 1.0} = +0.50$. Multiplying by learning rate $\eta = 0.05$ nudges the log-odds upward by $+0.025$ for every sample in this leaf.

## Solution 5 (PAVA Isotonic Regression)
1. Start with blocks: `[0]` (mean 0.0), `[1]` (mean 1.0), `[0]` (mean 0.0), `[1]` (mean 1.0).
2. Block 2 (1.0) > Block 3 (0.0) violates monotonicity $\implies$ pool them into `[1, 0]` (mean `0.5`).
3. Check monotonicity across remaining blocks: `0.0 <= 0.5 <= 1.0` — valid!
4. Final calibrated values at $(0.1, 0.3, 0.5, 0.8)$ are `(0.0, 0.5, 0.5, 1.0)`.

## Solution 6 (Epistemic Boundary on Concept Drift)
`autumn_rollout` consists of **30 learners completely disjoint** from `spring_pilot`'s 42 learners. Suppose the true environment $P(Y \mid X, Z)$ did not change at all, but Autumn's 30 learners simply had lower *unobserved* baseline mastery $Z$ not captured by `X_pre`. That unobserved cohort difference produces the exact same negative residual $\mathbb{E}[y - \hat{p}(x)] < 0$ as genuine assessment-difficulty drift. Separating the two requires either repeated learners across both time periods or randomized cohort assignment.

## Solution 7 (Greedy vs. Exact 0/1 Knapsack DP)
- **Greedy by score**: Picks Topic C (`45 min`, score `1.25`). Remaining budget is `5 min`, so no other topic fits. Total score = **`1.25`**.
- **Exact 0/1 DP**: Picks Topic A (`20 min`, `0.70`) + Topic B (`30 min`, `0.80`) = `50 min`. Total score = **`1.50`** (+20% higher value within the exact same 50-minute budget!).
