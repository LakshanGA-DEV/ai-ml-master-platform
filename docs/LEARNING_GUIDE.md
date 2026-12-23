# Adaptive ML Lab — Comprehensive Learning Guide

This guide teaches every major ML, mathematical, DSA, and software-architecture concept implemented in `adaptive_ml_lab`. Each module pairs intuition, mathematical reasoning, a worked numerical example, a short conceptual code/algorithmic trace, and an independent exercise. **All solutions are in `docs/SOLUTIONS.md`.**

## 1. Feature Contracts & Data Leakage (`config.py`, `features.py`)
- **Intuition**: A model deployed at the *beginning* of a study session can only see facts recorded strictly before the session starts. Including `post_session_quiz_score` ($r=0.8319$), `next_attempt_passed_future` ($r=0.4467$), or `minutes_spent_in_session` ($r=-0.1841$) lets the model cheat offline while failing completely in production.
- **Worked Proof from This Repo**: Our controlled leaky experiment (`evaluation.py`) retains 74 duplicate rows, uses a random 80/20 split (22 duplicate `event_id`s appear in both train and test), applies global scaling, and includes the 3 leaky columns. Result: fake **ROC-AUC = 0.9878** and **Brier = 0.0407**, compared to our honest clean `TEST_FINAL` **ROC-AUC = 0.7313** and **Brier = 0.2109**.
- **Exercise 1**: Suppose you compute `prereq_avg_prior_accuracy` using `ts_prev <= ts_curr` instead of `ts_prev < ts_curr`. Describe a realistic logging edge case where `<=` leaks target information, and check how `test_strictly_prior_prereq_accuracy_no_same_timestamp_leakage` in `tests/test_ingestion_and_catalog.py` catches it.

## 2. Holdout Firewalls, Temporal CV & Grouped CV (`splits.py`)
- **Intuition**: Random K-Fold assumes rows are independent. Learner logs violate independence along two axes: **time** (learners progress to harder topics and conditions shift) and **identity** (the same learner generates 75–112 correlated rows).
- **Architecture**:
  - `DEV_SPRING` (`spring_pilot`, 3,941 rows, 42 learners) is the *only* pool used for preprocessing fit, hyperparameter tuning (3-fold expanding-window temporal CV + 5-fold grouped-by-learner CV), post-hoc calibration (`DEV_CAL`, the next 20% after the 60% used for fitting), and model and threshold selection (`DEV_SELECT`, the last 20%).
  - `TEST_FINAL` (`autumn_rollout`, 2,814 rows, 30 unseen learners) is evaluated once on frozen models.
- **Exercise 2**: Why did we run *both* `expanding_window_temporal_splits` AND `grouped_learner_kfold` inside `DEV_SPRING` instead of picking just one? What distinct failure mode does each expose?

## 3. Empirical-Bayes Cold-Start Smoothing & Missing-History Indicators (`features.py`)
- **Intuition**: Missingness in `prior_accuracy_on_topic` has two meanings: 3,132 structural first attempts (`attempt == 1`) and 60 repeat-attempt telemetry gaps (`attempt > 1`). Filling both with `0.0` falsely tells the model "this learner failed 100% of prior attempts."
- **Mathematics**: Under a Beta-Binomial conjugate prior centered at the training-fold difficulty first-attempt pass rate $\bar{y}_{\text{train, first}}(d(t))$ with pseudocount $m = 10$:
  $$\tilde{p}_{\text{topic}, 0}(t) = \frac{k_{\text{train}, t} + m \cdot \bar{y}_{\text{train, first}}(d(t))}{n_{\text{train}, t} + m}$$
- **Exercise 3**: In `TabularPreprocessor.fit()`, what happens if you fit `topic_eb_priors_` on the full dataset *before* calling `grouped_learner_kfold`? Compute the smoothed prior for a topic with $n=5, k=4$, difficulty prior $\bar{y}=0.40$, and $m=10$.

### Learner-history features (`history.py`)
- **Intuition**: Passing a hard topic says more about a learner than passing an easy one. Each past session gets a surprise score $s_i = y_i - e(d_i)$, where $e(d)$ is a fixed expected pass rate for difficulty $d$.
- **Mathematics**: With $n$ finished sessions, ability is $\frac{\sum_i s_i}{n + 5}$. The 5 acts like five average sessions, so one lucky pass does not make someone an expert.
- **Leakage rule**: Only sessions with a timestamp strictly before the current one count. `tests/test_history.py` flips every current and future outcome and checks that the row does not move.
- **Exercise 3b**: A new learner passes one topic of difficulty 3. With $e(3) = 0.411$, compute the ability value, then explain why dividing by $n$ alone would be risky.

## 4. L2 Logistic Regression & Second-Order CPU GBDT (`modeling.py`)
- **Logistic Regression (L-BFGS-B)**: Minimizes regularized binary cross-entropy:
  $$J(w_0, \mathbf{w}) = \frac{1}{N}\sum_{i=1}^N \left[\ln(1 + e^{z_i}) - y_i z_i\right] + \frac{\lambda}{2N}\|\mathbf{w}\|_2^2, \quad \nabla_{\mathbf{w}} J = \frac{1}{N} X^\top(\sigma(\mathbf{z}) - \mathbf{y}) + \frac{\lambda}{N}\mathbf{w}$$
  Note that intercept $w_0$ is intentionally unpenalized so the model matches the training base rate.
- **Second-Order GBDT**: At boosting round $m$, each sample has gradient $g_i = \hat{p}_i - y_i$ and Hessian $h_i = \hat{p}_i(1 - \hat{p}_i)$. Each shallow regression tree leaf $L$ receives the optimal Newton step with L2 leaf regularization $\lambda_{\text{leaf}}$:
  $$w_L^* = -\frac{\sum_{i \in L} g_i}{\sum_{i \in L} h_i + \lambda_{\text{leaf}}}$$
  Split gain is $\text{Gain} = \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}$.
- **Exercise 4**: A candidate GBDT leaf contains 4 samples with $\hat{p} = [0.5, 0.5, 0.5, 0.5]$ and $y = [1, 1, 1, 0]$. With $\lambda_{\text{leaf}} = 1.0$, compute $G = \sum g_i$, $H = \sum h_i$, and the optimal leaf step $w_L^*$.

## 5. Probability Calibration: Platt Scaling vs. PAVA Isotonic Regression (`modeling.py`, `evaluation.py`)
- **Platt Scaling**: Fits a 2-parameter sigmoid $\sigma(a \cdot \text{logit}(\hat{p}) + b)$ on held-out calibration logits (`DEV_CAL`). Low variance, smooth, assumes sigmoidal distortion.
- **Isotonic Regression (PAVA)**: Sorts calibration samples by $\hat{p}$ and pools adjacent blocks whenever their empirical pass rates violate monotonicity ($\bar{y}_{k} > \bar{y}_{k+1}$). Zero parametric shape assumption, but higher variance on small calibration sets (on `TEST_FINAL`, `gbdt_isotonic` has `ECE=0.0655` against `0.0604` for `gbdt_platt`).
- **Exercise 5**: Trace PAVA by hand on 4 sorted calibration points: $(0.1, 0), (0.3, 1), (0.5, 0), (0.8, 1)$. What are the final pooled block values?

## 6. Covariate Shift vs. Conditional Shift Diagnostics (`drift.py`)
- **Covariate Shift ($P(X)$)**: Measured without targets via a grouped-learner domain classifier (Spring vs. Autumn) and Population Stability Index ($\text{PSI} = \sum (q_k - p_k)\ln(q_k / p_k)$). On our dataset, cross-cohort domain AUC is `0.7043`, so autumn learners can partly be told apart from spring ones. Among the single features, `prior_accuracy_all_topics` has `PSI=0.2340`, and difficulty climbs each month within both cohorts.
- **Conditional Shift ($P(Y \mid X)$)**: Measured via signed residuals $r_i = y_i - \hat{p}(x_i)$ with 95% bootstrap CIs. On `TEST_FINAL`, mean residual is `-0.0608` (95% CI `[-0.0787, -0.0443]`), negative in all 5 predicted-probability quintiles — consistent with concept drift and/or unobserved cohort-level learner propensity differences.
- **Exercise 6**: Explain why a negative residual of `-0.0608` across all 5 quintiles on `TEST_FINAL` STILL does not constitute causal proof that the assessment became harder.

## 7. DAGs, Kahn's Topological Sort, ZPD Kernel & 0/1 DP Time-Budget Packing (`graph.py`, `recommender.py`)
- **Kahn's Algorithm (Min-Heap)**: Maintains in-degrees and pops the lexicographically smallest 0-in-degree node in $O((|V|+|E|)\log|V|)$ time. Guarantees determinism and catches cycles immediately when `len(order) < |V|`.
- **ZPD Kernel vs. Naive $1 - \hat{p}$**: $W_{\text{ZPD}}(\hat{p}) = \exp(-(\hat{p} - p^*)^2 / (2\sigma_p^2))$ avoids recommending impossibly hard topics ($\hat{p} \to 0$).
- **Exact 0/1 Knapsack DP**: Given ready topics with estimated minutes $w_i$ and composite priority scores $v_i$, `dp[i][b] = max(dp[i-1][b], dp[i-1][b - w_i] + v_i)` finds the exact optimal study plan within budget $B$ in $O(|V| \cdot B)$ time.
- **Exercise 7**: You have budget $B = 50$ minutes and 3 ready topics: Topic A (`20 min, score 0.70`), Topic B (`30 min, score 0.80`), Topic C (`45 min, score 1.25`). Compare what a greedy-by-score picker chooses versus exact 0/1 DP.
