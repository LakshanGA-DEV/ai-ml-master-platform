# Adaptive Recommender — 3 Learner Scenario Walkthroughs

## Scenario 1: Brand-New Cold-Start Learner (0 prior events, 60-min budget)
- **Prior Events**: 0 | **Cold-Start Learner**: True | **Budget**: 60 min (Scheduled: 60 min)

| Topic | Track | Diff | Est. Min | Mode | ML P(pass) | ZPD | Unlock | Recency | Total Score |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `E003` Functions, arguments and return values | Python APIs and ML Systems | 1 | 20 | `new_topic` | 0.515 | 0.987 | 1.000 | 0.500 | **0.894** |
| `M009` Features, labels and samples | Machine Learning | 1 | 20 | `new_topic` | 0.543 | 1.000 | 0.682 | 0.500 | **0.804** |
| `A001` What an AI agent is | Agentic AI | 1 | 20 | `new_topic` | 0.534 | 0.997 | 0.273 | 0.500 | **0.680** |

- **Sample Blocked Topic**: `A002` (Agents versus workflows) — waiting on `A001`.
- **Unmodeled Catalog Queue**: 344 topics outside the 56-topic lab (explicitly separated with `prereq_graph_coverage='missing'` and no fabricated probabilities).

## Scenario 2: Struggling Intermediate Learner (learner_037, mid-course, 75-min budget)
- **Prior Events**: 45 | **Cold-Start Learner**: False | **Budget**: 75 min (Scheduled: 60 min)

| Topic | Track | Diff | Est. Min | Mode | ML P(pass) | ZPD | Unlock | Recency | Total Score |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `E008` Exceptions and error handling | Python APIs and ML Systems | 1 | 20 | `spaced_revision` | 0.467 | 0.931 | 0.000 | 0.671 | **0.750** |
| `E003` Functions, arguments and return values | Python APIs and ML Systems | 1 | 20 | `remediation` | 0.328 | 0.601 | 1.000 | 0.476 | **0.696** |
| `M009` Features, labels and samples | Machine Learning | 1 | 20 | `remediation` | 0.318 | 0.575 | 0.682 | 0.201 | **0.532** |

- **Sample Blocked Topic**: `A002` (Agents versus workflows) — waiting on `A001`.
- **Unmodeled Catalog Queue**: 344 topics outside the 56-topic lab (explicitly separated with `prereq_graph_coverage='missing'` and no fabricated probabilities).

## Scenario 3: Advanced Learner Returning After 21 Days (learner_021, 60-min budget)
- **Prior Events**: 80 | **Cold-Start Learner**: False | **Budget**: 60 min (Scheduled: 60 min)

| Topic | Track | Diff | Est. Min | Mode | ML P(pass) | ZPD | Unlock | Recency | Total Score |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `E003` Functions, arguments and return values | Python APIs and ML Systems | 1 | 20 | `spaced_revision` | 0.870 | 0.348 | 1.000 | 1.000 | **0.824** |
| `M003` Supervised learning | Machine Learning | 1 | 20 | `spaced_revision` | 0.868 | 0.351 | 0.636 | 1.000 | **0.717** |
| `M009` Features, labels and samples | Machine Learning | 1 | 20 | `spaced_revision` | 0.901 | 0.281 | 0.682 | 1.000 | **0.695** |

- **Sample Blocked Topic**: `A027` (Grounded answers and source citations) — waiting on `A015`.
- **Unmodeled Catalog Queue**: 344 topics outside the 56-topic lab (explicitly separated with `prereq_graph_coverage='missing'` and no fabricated probabilities).
