# Adaptive ML Lab — Forensic Data Audit Report

## 1. Input Integrity Summary
- **Authoritative Catalog**: 400 unique topics.
- **Experimental Lab Subset**: 56 unique topics (60 seed prerequisite edges, max depth 9, 0 cycles).
- **Unmodeled Catalog Topics**: 344 topics have no seed prerequisite edges and no training logs.
- **Event Logs**: 6829 raw rows -> **6755** unique events after removing **74** exact `event_id` duplicates.
- **Unsorted Raw Timestamps**: 3412 adjacent out-of-order timestamp pairs in raw CSV.

## 2. Post-Session & Future Leakage Columns (Strictly Excluded)
- `post_session_quiz_score`: Pearson $r = 0.8319$ with target (measured AFTER session).
- `next_attempt_passed_future`: Pearson $r = 0.4467$ with target (FUTURE label).
- `minutes_spent_in_session`: Pearson $r = -0.1841$ with target (measured AFTER session).

## 3. Structural vs. Telemetry Missingness
- `prior_accuracy_on_topic`: 3132 structural first-attempt NaNs + 60 repeat-attempt telemetry NaNs.
- `prior_accuracy_all_topics`: 72 first-learner-event NaNs + 175 later telemetry NaNs.
- `confidence_before_session_1_to_5`: 179 missing values.

## 4. Cohort Boundaries & Epistemic Caveat
| Cohort | Events | Learners | Pass Rate | Mean Difficulty | Time Window |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `autumn_rollout` | 2814 | 30 | 0.4421 | 2.262 | 2026-08-31 06:43:00 to 2026-11-14 06:46:00 |
| `spring_pilot` | 3941 | 42 | 0.5060 | 2.218 | 2026-06-01 19:27:00 to 2026-08-14 15:24:00 |

> **Non-Blind Holdout Disclosure**: Descriptive statistics for autumn_rollout were inspected during data auditing. Therefore, autumn_rollout is a strictly isolated prospective holdout (zero fitting, tuning, or calibration access) rather than a completely blind evaluation set.
