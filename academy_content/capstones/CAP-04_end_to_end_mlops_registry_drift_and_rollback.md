# CAP-04 — End-to-End Local MLOps Pipeline: Versioned Registry, FastAPI Inference, Drift Monitor & Auto-Rollback

## 1. Real-World Problem Definition
Production ML failures rarely stem from training-loop syntax errors; they arise from corrupted upstream feature pipelines, unverified model swaps, stale caches, pickle deserialization vulnerabilities, and undetected covariate or concept drift. This capstone builds a complete local-first MLOps lifecycle that trains, validates, registers, serves, monitors, and rolls back models deterministically.

## 2. Functional Requirements
- Immutable SHA-256 dataset snapshotter and deterministic training DAG with champion-vs-challenger promotion gate.
- Safe non-pickle Model Registry in SQLite (`model_versions`, `deployments`, `drift_events`) storing JSON/NPZ weights + SHA-256 checksums.
- Typed HTTP inference service exposing `/healthz`, `/readyz`, and `/v1/predict` with strict schema/NaN/Inf rejection.
- Deterministic hash-based canary router (e.g., 10% traffic to challenger by `user_id` hash) and PSI/ECE drift monitor.
- Guarded rollback controller switching active pointer to the latest verified healthy version in `< 5` seconds.

## 3. Nonfunctional Requirements
- Zero `pickle`/`joblib` usage anywhere in serialization or inference paths.
- p99 single-request CPU inference latency `< 25` ms with structured JSON request/version logging.
- Every registry transition is transactional, idempotent, and audit-logged.

## 4. Architecture and Workflow Diagram
```text
[SHA-256 Data Snapshot] -> [Data Quality Gate] -> [Champion vs Challenger Trainer]
                                  |                         |
                         (quarantine bad data)        (safe JSON/NPZ)
                                                            v
[Client] -> [Typed HTTP API + Versioned Cache] <-> [SQLite Model Registry]
                   |                                        ^
                   v                                        |
            [PSI/ECE Drift Monitor] ----(auto-rollback)-----+
```

## 5. Data Structures and Algorithm Choices
- **Model Registry:** SQLite WAL-mode tables with `UNIQUE(model_version)` and `CHECK` constraints on status transitions (`staged -> canary -> active -> retired | rolled_back`).
- **Canary Bucketing:** `int(hashlib.sha256(user_id.encode()).hexdigest()[:8], 16) % 100 < canary_pct` for sticky per-user routing.
- **Drift Detection:** 10-bin quantile Population Stability Index (`PSI > 0.25` alert) + rolling Brier/ECE check when delayed labels arrive.

## 6. Required ML/DL Concepts and Mathematics
- **Population Stability Index:** $\text{PSI} = \sum_{b=1}^B (q_b - p_b)\ln(q_b / p_b)$ with $\epsilon$-clipping to prevent division by zero.
- **Data-Quality vs. True-Drift Separation:** Distinguishing abrupt schema/unit corruption (block retraining, alert data engineering) from gradual valid covariate/concept shift (trigger gated challenger retrain).
- **Artifact Integrity:** SHA-256 verification before loading weights into serving memory.

## 7. Dataset and Evaluation Plan
- **Dataset:** Synthetic tabular stream generator emitting 3 sequential regimes: (1) clean baseline, (2) upstream unit-scaling bug (`100x` corruption), and (3) true gradual covariate+concept drift.
- **Primary Metrics:** 100% schema rejection on NaN/Inf/wrong-dim payloads, p99 latency `< 25ms`, drift detection precision/recall across fault drills, and rollback recovery time `< 5s`.

## 8. Implementation Milestones
1. **M1:** Safe JSON/NPZ model serializer with SHA-256 digests and transactional SQLite Model Registry.
2. **M2:** Typed inference handler (`/healthz`, `/readyz`, `/v1/predict`) with version-namespaced LRU cache.
3. **M3:** Deterministic canary router and PSI/ECE drift monitor.
4. **M4:** Automated fault-injection drill proving corrupted data halts retraining while true drift triggers gated promotion and `< 5s` rollback.

## 9. Testing and Debugging Requirements
- Integration tests verifying `pickle` is never imported and tampered weight files raise `ValueError`.
- Fault-injection test proving the 100x unit-bug blocks auto-retraining rather than poisoning the champion.
- Rollback test proving pointer switch immediately restores prior verified predictions with zero stale cache hits.

## 10. Performance and Reliability Criteria
- Zero dropped requests during version pointer swap; p99 CPU latency `< 25ms`.
- 100% pass rate across all unit, contract, and fault-injection tests.

## 11. Independent Extension Tasks
- Add shadow-mode traffic mirroring that logs challenger predictions asynchronously without affecting live responses.
- Export Prometheus-compatible histogram buckets for inference latency and drift gauges.

## 12. Grading Rubric
| Dimension | Weight | Full Credit Criteria |
|---|---:|---|
| Safe Registry & Serialization | 25% | Zero pickle, SHA-256 verified JSON/NPZ, transactional SQLite registry |
| Typed Serving & Versioned Cache | 25% | Strict NaN/Inf/schema rejection, separate health/ready probes, version-isolated cache |
| Drift Monitor & Fault-Injection Drills | 25% | Correctly blocks bad-data retrain and detects true drift via PSI/ECE |
| Canary Routing, Rollback & Tests | 25% | Sticky canary bucketing, <5s verified rollback, 100% passing test suite |
