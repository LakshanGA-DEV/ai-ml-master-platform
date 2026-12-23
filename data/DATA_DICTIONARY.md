# Data Dictionary and Benchmark Assumptions

All learner IDs, behaviors, quiz results and history are **synthetic** and reproducibly generated. This is not real student data; correlations may be artifacts of the generator. Logs are intentionally imperfect and NOT guaranteed to be sorted by timestamp.

## Prediction contract to investigate
The intended product question is: **At the BEGINNING of a planned topic-practice session, how likely is the learner to pass that session's assessment?** This is a classification benchmark, not a causal estimate of the benefit of studying a topic. The `passed_current_attempt` field is the target, and cannot be a feature.

## Available columns
| column | meaning | first available |
|---|---|---|
| event_id | nominal unique log-event identifier | event logging |
| learner_id | anonymized synthetic learner ID | before session |
| event_timestamp | when event was recorded; order the events using this, not CSV row order | session start / logging; verify semantics |
| topic_id | selected curriculum topic | before session |
| cohort | synthetic product rollout group | before session |
| study_mode_planned | selected activity category | before session |
| device | synthetic device category | before session |
| attempt_number_on_topic_before_session | including the session about to begin | before session |
| prior_accuracy_on_topic | prior outcomes summarized up to (but not including) this event; may be missing | before session |
| prior_accuracy_all_topics | prior outcomes summary; may be missing | before session |
| days_since_last_topic_practice | blank on first encounter | before session |
| confidence_before_session_1_to_5 | synthetic self-reported confidence; sometimes missing | before session |
| topic_difficulty_1_to_5 | synthetic curriculum difficulty heuristic | before session |
| minutes_spent_in_session | measured after session completion | AFTER session |
| post_session_quiz_score | score measured on current session | AFTER session |
| next_attempt_passed_future | synthetic label referring to a future attempt | AFTER session / FUTURE |
| passed_current_attempt | observed session success indicator, 0 or 1 | AFTER session (target) |

## Ground truth caveats
- The generator models a latent learner propensity and changing cohort conditions; this is NOT an estimate of actual human learning.
- Duplicated logs are present: the same `event_id` can recur. This is a data quality issue, not a new attempt.
- Missing fields are present. Blank prior-history fields can mean no prior history or missing measurement; investigate rather than arbitrarily filling with zero.
- Cohorts and time are correlated; naive random splits can hide generalization problems.
- `prerequisite_edges_seed.csv` is a partial DAG, not a full set of prerequisite edges for 400 topics. Lack of an edge does not prove independence.
- No ground-truth optimum recommendation policy is provided. Recommender ranking can be tested for rules, but real-world effectiveness requires prospective evaluation.
