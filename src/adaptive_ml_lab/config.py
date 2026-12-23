"""Central configuration, feature contracts, and constants for Adaptive ML Lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RANDOM_SEED: int = 42

TARGET_COLUMN: str = "passed_current_attempt"
EVENT_ID_COLUMN: str = "event_id"
LEARNER_ID_COLUMN: str = "learner_id"
TIMESTAMP_COLUMN: str = "event_timestamp"
COHORT_COLUMN: str = "cohort"
TOPIC_ID_COLUMN: str = "topic_id"

DEV_COHORT_NAME: str = "spring_pilot"
FINAL_HOLDOUT_COHORT_NAME: str = "autumn_rollout"

# Summaries of the learner's own finished sessions (see history.py), with the fixed
# scale used for each. Fixed scales keep labels out of the training-set scaler.
HISTORY_FEATURE_SCALES: dict[str, float] = {
    "learner_sessions_log": 1.0,
    "learner_ability": 0.15,
    "learner_recent_ability": 0.20,
    "learner_past_quiz": 0.10,
    "topic_past_quiz": 0.10,
    "learner_past_minutes": 0.30,
}
HISTORY_FEATURES: tuple[str, ...] = tuple(HISTORY_FEATURE_SCALES)

# Strict pre-session feature allow-list (information genuinely available BEFORE session starts)
PRE_SESSION_NUMERIC_FEATURES: tuple[str, ...] = (
    "attempt_number_on_topic_before_session",
    "prior_accuracy_on_topic",
    "prior_accuracy_all_topics",
    "days_since_last_topic_practice",
    "confidence_before_session_1_to_5",
    "topic_difficulty_1_to_5",
    "prereq_avg_prior_accuracy",
    *HISTORY_FEATURES,
)

PRE_SESSION_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "topic_id",
    "track",
    "study_mode_planned",
    "device",
)

MISSING_HISTORY_INDICATOR_FEATURES: tuple[str, ...] = (
    "is_first_topic_attempt",
    "is_first_learner_event",
    "missing_prior_acc_topic_telemetry",
    "missing_prior_acc_all_telemetry",
    "missing_confidence_before_session",
    "missing_prereq_prior_acc",
)

# Strict deny-list: post-session, future, identifier, or cohort-confounded columns
FORBIDDEN_LEAKY_COLUMNS: frozenset[str] = frozenset(
    {
        "minutes_spent_in_session",
        "post_session_quiz_score",
        "next_attempt_passed_future",
        TARGET_COLUMN,
        COHORT_COLUMN,
        EVENT_ID_COLUMN,
        LEARNER_ID_COLUMN,
        TIMESTAMP_COLUMN,
    }
)

# Transparent pre-session duration heuristic (minutes) by base_difficulty_1_to_5
DIFFICULTY_DURATION_MINUTES: dict[int, int] = {
    1: 20,
    2: 25,
    3: 35,
    4: 45,
    5: 55,
}


class LockedHoldoutError(RuntimeError):
    """Raised when development/tuning/calibration code attempts to access TEST_FINAL."""


@dataclass(frozen=True)
class RecommenderConfig:
    """Explicit heuristic parameters for prerequisite-aware recommendation."""

    zpd_target_prob: float = 0.55
    zpd_sigma: float = 0.22
    prereq_ready_threshold: float = 0.60
    weight_zpd: float = 0.50
    weight_unlock: float = 0.30
    weight_recency: float = 0.20
    recency_horizon_days: float = 30.0
    revision_min_days: float = 14.0
    revision_boost: float = 0.15


def default_repo_root() -> Path:
    """Return the repository root directory."""
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "data" / "curriculum_400.csv").is_file():
        return checkout
    import sysconfig
    return Path(sysconfig.get_path("data")) / "share" / "adaptive-ml-lab"
