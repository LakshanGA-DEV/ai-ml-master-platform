# CAP-02 — Leakage-Proof Multi-Horizon Hierarchical Demand Forecasting Engine

## 1. Real-World Problem Definition
Retail, cloud capacity, and supply-chain operations must forecast demand across multiple horizons ($h \in \{1, 7, 14, 28\}$ days) and nested hierarchies (SKU $\to$ Store $\to$ Region $\to$ Total) under intermittent spikes, promotions, stockouts, and calendar seasonality. Naive forecasting pipelines routinely suffer from three silent production failures:
1. **Temporal Leakage**: Using global normalization, future promotional calendars known only retrospectively, or random $K$-fold cross-validation instead of rolling-origin evaluation.
2. **Hierarchical Incoherence**: Independently forecasting SKU and Region totals so bottom-level predictions do not sum to upper-level budgets ($\sum_{i \in r} \hat{y}_{i,t+h} \neq \hat{y}_{r,t+h}$).
3. **Uncalibrated Uncertainty**: Delivering only point forecasts when inventory replenishment requires calibrated quantiles ($q_{0.10}, q_{0.50}, q_{0.90}$) to optimize asymmetric holding vs. stockout costs.

Your mission is to engineer a reproducible, CPU-friendly, leakage-proof multi-horizon forecasting engine with rolling-origin backtesting, MinT-style/projection hierarchical reconciliation, and conformalized quantile intervals.

## 2. Functional Requirements
1. **Strict Panel Ingestion & Validation**: Ingest panel time series (`sku_id`, `store_id`, `region_id`, `date`, `units_sold`, `price`, `promo_flag`, `in_stock_flag`), validate monotonic timestamps per series, and impute missing calendar dates explicitly without forward-filling future demand.
2. **Causal Feature Pipeline**: Generate strictly past-only lag features (`lag_1, lag_7, lag_14, lag_28`), shifted rolling statistics (`mean`, `std`, `zero_rate`), Fourier calendar harmonics, and known-in-advance exogenous indicators (`day_of_week`, `planned_promo_flag`).
3. **Multi-Horizon Modeling**: Support both direct horizon-specific gradient-boosted/ridge quantile models and a seasonal naive baseline ($y_{t+h} = y_{t+h-7}$) plus exponential smoothing benchmark.
4. **Hierarchical Reconciliation**: Implement bottom-up, top-down, and generalized least squares (MinT diagonal shrinkage) reconciliation ensuring exact summation coherence $\tilde{\mathbf{y}} = \mathbf{S}\mathbf{G}\hat{\mathbf{y}}$.
5. **Calibrated Probabilistic Intervals**: Produce pinball-loss quantile forecasts ($\tau \in \{0.1, 0.5, 0.9\}$) plus split-conformal calibration on a dedicated calibration fold to guarantee finite-sample marginal coverage.
6. **CLI & Artifact Reporting**: Provide reproducible CLI commands (`train`, `backtest`, `reconcile`, `audit`) emitting JSON metric summaries and per-horizon error breakdowns.

## 3. Nonfunctional Requirements
- **Determinism**: All random seeds, fold boundaries, and tie-breaking rules must be fixed and logged so repeated runs reproduce identical metrics to $10^{-10}$.
- **CPU Efficiency**: Full 5-origin rolling backtest across 50 SKUs $\times$ 730 days must complete in under 90 seconds on a standard 4-core CPU with $< 1.5\text{ GB}$ RAM.
- **Zero Future-Data Leakage**: A holdout mutation test altering all targets after origin $T_0$ must leave every feature, scaler parameter, and trained model weight prior to $T_0$ bitwise identical.
- **Auditability**: Every forecast artifact must embed schema version, origin timestamp, feature-list hash, and calibration fold coverage diagnostics.

## 4. Architecture and Workflow Diagram
```text
[Raw Panel CSV/Parquet]
        │
        ▼
[Calendar & Schema Validator] ──► (Missing-date gap report, stockout censor flags)
        │
        ▼
[Rolling-Origin Splitter] (Origins T_1 < T_2 < ... < T_K, embargo = max_horizon)
        │
        ├──► [Train-Only Causal Feature & Scaler Fit] (shifted lags, Fourier, target stats)
        │           │
        │           ▼
        │    [Direct Multi-Horizon Quantile Models] (h in {1, 7, 14, 28}, tau in {0.1, 0.5, 0.9})
        │           │
        │           ▼
        ├──► [Calibration Fold] ──► [Conformal Quantile Adjustment (CQR)]
        │                                   │
        ▼                                   ▼
[Summing Matrix S & Residual Covariance W] ──► [MinT Hierarchical Reconciliation]
                                                    │
                                                    ▼
                                     [Coherent Probabilistic Forecast + Audit Report]
```

## 5. Data Structures and Algorithm Choices
- **Summing Matrix $\mathbf{S} \in \{0,1\}^{m \times n_b}$**: Stored as a sparse or compact NumPy array mapping $n_b$ bottom-level SKU series to all $m$ hierarchy nodes (Total, Region, Store, SKU).
- **Rolling-Origin Indexer**: Precomputed `(train_idx, cal_idx, test_idx)` tuples enforcing $\max(t_{\text{train}}) + h \le \min(t_{\text{cal}})$ and $\max(t_{\text{cal}}) + h \le \min(t_{\text{test}})$ so multi-step targets never overlap across splits.
- **Algorithm Selection**:
  - *Baseline*: Seasonal Naive ($s=7$) and damped Holt-Winters.
  - *Direct Quantile Forecaster*: Regularized linear quantile regression (IRLS / LP) and gradient boosted trees with pinball loss, avoiding recursive error accumulation at $h=28$.
  - *Reconciliation*: Diagonal-variance MinT ($\mathbf{P} = (\mathbf{S}^T \mathbf{W}_h^{-1} \mathbf{S})^{-1} \mathbf{S}^T \mathbf{W}_h^{-1}$) solved via Cholesky/QR rather than explicit matrix inversion for numerical stability.

## 6. Required ML/DL Concepts and Mathematics
1. **Pinball (Quantile) Loss**: For quantile level $\tau \in (0, 1)$,
   $$L_\tau(y, \hat{q}) = \max\big(\tau(y - \hat{q}),\, (\tau - 1)(y - \hat{q})\big).$$
2. **Weighted Absolute Percentage Error (WAPE) & Scaled Error (MASE)**:
   $$\text{WAPE} = \frac{\sum_{i,t} |y_{i,t} - \hat{y}_{i,t}|}{\sum_{i,t} |y_{i,t}|}, \qquad \text{MASE} = \frac{\frac{1}{H}\sum_{h=1}^H |y_{T+h} - \hat{y}_{T+h}|}{\frac{1}{T-s}\sum_{t=s+1}^T |y_t - y_{t-s}|}.$$
3. **Optimal Linear Reconciliation (MinT)**: Given base forecasts $\hat{\mathbf{y}}_h$ with in-sample one-step residual covariance $\mathbf{W}_h$, the minimum-trace unbiased coherent forecast is:
   $$\tilde{\mathbf{y}}_h = \mathbf{S}(\mathbf{S}^T \mathbf{W}_h^{-1} \mathbf{S})^{-1}\mathbf{S}^T \mathbf{W}_h^{-1}\hat{\mathbf{y}}_h.$$
4. **Conformalized Quantile Regression (CQR)**: On calibration residuals $E_i = \max(\hat{q}_{\alpha/2}(x_i) - y_i,\, y_i - \hat{q}_{1-\alpha/2}(x_i))$, compute the $(1-\alpha)(1 + 1/n_{\text{cal}})$ empirical quantile $Q_{1-\alpha}(E)$ and emit $[\hat{q}_{\alpha/2}(x) - Q,\, \hat{q}_{1-\alpha/2}(x) + Q]$.

## 7. Dataset and Evaluation Plan
- **Synthetic Benchmark Generator**: Build a deterministic multi-level retail panel generator with 2 Regions $\times$ 5 Stores $\times$ 5 SKUs ($n_b = 50$ bottom series, $m = 63$ total nodes) over 730 days, injecting weekly/annual seasonality, promotional lifts, intermittent zero-demand SKUs, and 3% random stockout censorship.
- **Validation Protocol**: 5 expanding rolling origins spaced 28 days apart; final 56-day window strictly frozen as a blind holdout inspected only after model selection is locked.
- **Primary Metrics**: Per-horizon WAPE, MASE, Pinball Loss (averaged over $\tau \in \{0.1, 0.5, 0.9\}$), 80% interval empirical coverage (target $0.80 \pm 0.03$), and maximum hierarchical coherence residual $\|\tilde{\mathbf{y}}_{\text{agg}} - \mathbf{S}_{\text{agg}}\tilde{\mathbf{y}}_{\text{bottom}}\|_\infty < 10^{-10}$.

## 8. Implementation Milestones
1. **Milestone 1 — Panel Generator & Temporal Validator**: Implement deterministic hierarchy generator, missing-date normalizer, and rolling-origin splitter with zero-overlap embargo assertions.
2. **Milestone 2 — Causal Feature Engine & Baselines**: Build shifted lag/rolling features, Fourier calendar encodings, and Seasonal Naive benchmark; verify holdout mutation invariance.
3. **Milestone 3 — Multi-Horizon Quantile Models & CQR**: Implement direct quantile models for $h \in \{1, 7, 14, 28\}$ and split-conformal calibration fold.
4. **Milestone 4 — MinT Reconciliation & Full Backtest CLI**: Implement $\mathbf{S}$ matrix construction, diagonal MinT solver, coherence tests, and end-to-end CLI report generation.

## 9. Testing and Debugging Requirements
- **Temporal Leakage Mutation Test**: Modify all rows with `date >= origin` to extreme values ($10^6$) and assert trained model parameters and pre-origin features remain identical.
- **Coherence Invariant Test**: Assert $\max |\tilde{\mathbf{y}} - \mathbf{S}\tilde{\mathbf{y}}_{\text{bottom}}| < 10^{-10}$ across all origins and horizons.
- **Quantile Non-Crossing Test**: Verify $\hat{q}_{0.10} \le \hat{q}_{0.50} \le \hat{q}_{0.90}$ for 100% of forecasts (applying isotonic rearrangement if needed).
- **Zero-Demand & Stockout Edge Cases**: Test all-zero series and 100%-stockout windows without producing `NaN`, `inf`, or division-by-zero in WAPE/MASE.

## 10. Performance and Reliability Criteria
- Beats Seasonal Naive MASE by at least 15% on aggregate and bottom levels across all 5 rolling origins.
- MinT reconciliation improves or matches bottom-level WAPE while strictly guaranteeing zero summation error.
- Conformalized 80% prediction intervals achieve empirical coverage within $[0.77, 0.84]$ on the frozen holdout without excessive width inflation ($< 15\%$ wider than uncalibrated intervals when already well-calibrated).
- End-to-end test suite passes in $< 20\text{ s}$ on CPU with zero warnings.

## 11. Independent Extension Tasks
1. **Stockout-Aware Censoring Correction**: Model `in_stock_flag == 0` days as right-censored observations rather than true zero demand and measure the WAPE improvement on high-velocity SKUs.
2. **Full Shrinkage Covariance MinT**: Replace diagonal $\mathbf{W}_h$ with Ledoit-Wolf shrinkage covariance over in-sample residuals and compare reconciliation accuracy under strong cross-SKU promotional cannibalization.
3. **Adaptive Conformal Inference (ACI)**: Update the conformal quantile threshold online under sudden regime shift (simulated 30% demand shock) and track recovery latency.

## 12. Grading Rubric
| Criterion | Unsatisfactory (0–59%) | Proficient (60–84%) | Mastery (85–100%) |
|---|---|---|---|
| **Leakage Hygiene & Temporal Protocol** | Random split or unshifted rolling features leak future targets. | Rolling-origin split with shifted features; basic sanity checks pass. | Strict embargoed origins, automated holdout-mutation invariance test, zero leakage verified. |
| **Mathematical & Reconciliation Rigor** | Incoherent forecasts or unstable explicit matrix inverse. | Bottom-up or MinT implemented; coherence holds within tolerance. | Numerically stable MinT via Cholesky/QR, exact coherence ($<10^{-10}$), and documented math derivations. |
| **Probabilistic Calibration** | Point forecasts only or severely under-covered intervals. | Pinball quantile models implemented; coverage measured. | Non-crossing quantiles with CQR calibration achieving target holdout coverage and sharp interval widths. |
| **Engineering & Testing Quality** | Monolithic scripts with no automated tests or reproducibility. | Clean modules with core unit tests and deterministic seed. | Full CLI, comprehensive edge-case/leakage/coherence tests, and complete audit artifacts. |
