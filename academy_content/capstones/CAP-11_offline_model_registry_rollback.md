# CAP-11 — Offline Model Registry, Shadow Evaluation and Verified Rollback Service

## 1. Project statement and objectives
Implement an **offline-first** model registry for versioned artifacts, metadata, datasets and evaluation results. Add a lightweight inference API with a separately logged shadow model and a deterministic rollback decision. Your task is to prove that the system can recover from bad model releases and interruptions **without** overwriting existing data or claiming validation-set improvements as real-world performance.

## 2. Target users and supported operations
A student engineer trains a baseline model and a candidate. They register both, run replay traffic without affecting the baseline response, compare quality/latency, and request promotion. The registry must support `register`, `list`, `get`, `shadow_evaluate`, `propose_promotion`, `approve`, `promote`, and `rollback`. Only the explicitly active version answers primary requests. Never install an untrusted serialized pickle from another source.

## 3. Required knowledge
M048 calibration, M051 boosted trees, M054/M055 tuning isolation, D029 checkpoint design, D030 inference-mode behavior, D031–D032 device/memory checks, A016 idempotent operation IDs and A019 secret/permission hygiene. Apply relevant DSA/system design ideas: content-addressed storage, transaction journals, atomic file rename, compare-and-swap version pointers and backpressure.

## 4. Architecture and data flow
```
train -> reproducible model+metadata -> digest -> immutable artifact directory
                                                 |
                               registry SQLite transactions (version/status)
                                                 |
local requests -> input validator -> ACTIVE MODEL -> response (user-visible)
                                |                |
                                +-> SHADOW MODEL +-> private metrics stream
                                                 |
                                  acceptance gate -> explicit approval -> atomic switch
                                                                |
                                          fault injection -> verified rollback pointer
```
The shadow never affects primary output. Personal study history is out of scope and must not be imported or mutated.

## 5. Versioned schemas and immutability
Design tables for `model_version(id,sha256,created_at,training_data_version,metrics,feature_contract,status)`, `deployment_history(event_id,from_version,to_version,actor,time,reason)`, `request_log(request_id,active_version,shadow_version,input_digest,primary_score,shadow_score,elapsed_ms)`, and `approval(proposal_id,actor,decision,policy_version)`. Use strict foreign keys and unique SHA-256 references. Immutable model content must not be replaced under the same ID. A versioned feature contract records shapes, types, missing-value policy and categorical vocabulary.

## 6. Milestones and engineering plan
M1: create synthetic dataset and leakage-safe chronological train/validation/final split. M2: fit logistic regression or a simple baseline; persist only safe inspectable parameters such as numeric arrays in JSON/NPZ with authenticated hashes. M3: implement transactional registry and a read-only list API. M4: implement deterministic active and shadow scoring with timestamps. M5: add admission gates, explicit approval and rollback. M6: build an automated fault-injection harness and reproduce every audit log. Preserve prior versions throughout.

## 7. ML validation protocol
Tune within development-train folds only. Reserve calibration and model-selection evidence appropriately, then perform a sealed final holdout evaluation once per approved comparison. Report ROC-AUC, PR-AUC, Brier/log-loss, subgroup slices, and latency with sample sizes and uncertainty. Candidate promotion requires *predeclared* margins for relevant metrics, no substantial regression in protected slices, successful input-contract checks, and latency/memory limits. Shadow observations are not labeled outcomes unless ground-truth labels are actually available.

## 8. Promotion gate and rollback decision rules
Suppose acceptance requires candidate Brier at most baseline Brier minus 0.005 and p95 latency below 50 ms. A baseline with Brier 0.210 and candidate with 0.208 improves by 0.002, so **fails** the Brier gate despite being slightly numerically better. A second candidate with Brier 0.203 but p95=80 ms also fails. Define an explicit rollback trigger for repeated invalid predictions or endpoint error-budget exhaustion. Avoid gating exclusively on noisy single-request outcomes.

## 9. Failure injection and recovery testing
Simulate: disk-full during model write, crash between pending and committed switch, registry row pointing to missing artifact, stale approval, digest mismatch, mismatched features, corrupted JSON/NPZ, slow shadow inference, and concurrent promotion attempts. Use atomic replace and SQLite `BEGIN IMMEDIATE` transactions. After each injected failure, verify exactly one active version, all surviving artifacts hash correctly, and the previous active version can be restored. Backup and restore are distinct from choosing a new champion.

## 10. Security, offline scope and operational limits
Bind the service to localhost; require CSRF protection for local-browser mutating operations and an explicit human approval token for promotions. Never accept uploaded pickle for arbitrary execution. Cap input size, shadow queue length, CPU threads, log retention and disk use. Redact sensitive feature values and passwords. Keep external requests at zero. Note that localhost-only does not by itself prevent another local process from accessing a socket; permission policy is still required.

## 11. Acceptance tests and release evidence
Deliver: source tree, environment lock, reproducible dataset generator, model versions, schema/migrations, model registry UI or CLI, traffic replay script, test report, metrics report, rollback demonstration and operator runbook. Tests: registration idempotency, content-digest mismatch, stale compare-and-swap, no two active versions, snapshot/restore with version history, typed input rejection, deterministic primary/shadow separation, performance gates, and simultaneous promotions. Run the entire scenario after unpacking into a fresh directory.

## 12. Grading rubric and extensions
100 points: immutable versioned storage 20; evaluation isolation and truthful ML metrics 20; promotion/rollback correctness 25; fault recovery and concurrency tests 20; documentation/operator usability 15. A release with unverified rollback or leaked final-test selection fails acceptance even if the UI works. Extensions: queue-backed shadow evaluation, conformal prediction sets, per-slice alerting with delayed labels, privacy budget policies, and replayable change-data-capture events. Reflect on which guarantees come from database transactions versus atomic filesystem operations and where the boundary between them can still fail.
