"""Leakage-safe learner-history features shared by training and recommendation.

Every feature describes sessions that finished before the current one starts. Sums are
shrunk towards zero by a pseudo-count, so a learner with little history stays close to
"average" instead of jumping to 0% or 100%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import HISTORY_FEATURES, TARGET_COLUMN, TIMESTAMP_COLUMN, TOPIC_ID_COLUMN

ABILITY_PRIOR_SESSIONS = 5.0
RECENT_PRIOR_SESSIONS = 3.0
RECENT_DECAY = 0.9
QUIZ_PRIOR_SESSIONS = 4.0
TOPIC_PRIOR_SESSIONS = 2.0
TYPICAL_SESSION_MINUTES = 35.0


def expected_pass_rate(difficulty: np.ndarray) -> np.ndarray:
    """Fixed difficulty curve, so passing a hard topic counts for more than an easy one.

    The constants are chosen by hand and never fitted, which keeps labels out of them.
    """
    return 1.0 / (1.0 + np.exp(0.45 * (np.asarray(difficulty, dtype=float) - 2.2)))


class LearnerHistory:
    """Past sessions of one learner, queried strictly before a given moment."""

    def __init__(self, events: pd.DataFrame) -> None:
        self.timestamps = events[TIMESTAMP_COLUMN].to_numpy()
        self.topics = events[TOPIC_ID_COLUMN].astype(str).to_numpy()
        passed = events[TARGET_COLUMN].to_numpy(dtype=float)
        self.surprise = passed - expected_pass_rate(events["topic_difficulty_1_to_5"].to_numpy(dtype=float))
        self.quiz = self._optional(events, "post_session_quiz_score", scale=100.0) - 0.5
        self.minutes = (self._optional(events, "minutes_spent_in_session") - TYPICAL_SESSION_MINUTES) / 20.0

    @staticmethod
    def _optional(events: pd.DataFrame, column: str, scale: float = 1.0) -> np.ndarray:
        if column not in events.columns:
            return np.full(len(events), np.nan)
        return events[column].to_numpy(dtype=float) / scale

    def before(self, moment: np.datetime64 | pd.Timestamp, topic_id: str) -> dict[str, float]:
        """Return HISTORY_FEATURES using only sessions with timestamp < moment."""
        past = self.timestamps < np.datetime64(moment)
        n = int(past.sum())
        if n == 0:
            return dict.fromkeys(HISTORY_FEATURES, 0.0)
        surprise = self.surprise[past]
        same_topic = past & (self.topics == topic_id)
        weights = RECENT_DECAY ** np.arange(n)[::-1]
        return {
            "learner_sessions_log": float(np.log1p(n)),
            "learner_ability": float(surprise.sum() / (n + ABILITY_PRIOR_SESSIONS)),
            "learner_recent_ability": float(weights @ surprise / (weights.sum() + RECENT_PRIOR_SESSIONS)),
            "learner_past_quiz": float(np.nansum(self.quiz[past]) / (n + QUIZ_PRIOR_SESSIONS)),
            "topic_past_quiz": float(np.nansum(self.quiz[same_topic]) / (same_topic.sum() + TOPIC_PRIOR_SESSIONS)),
            "learner_past_minutes": float(np.nansum(self.minutes[past]) / (n + ABILITY_PRIOR_SESSIONS)),
        }


def add_history_features(events: pd.DataFrame, learner_column: str) -> pd.DataFrame:
    """Add HISTORY_FEATURES to events already sorted by timestamp."""
    values = np.zeros((len(events), len(HISTORY_FEATURES)), dtype=float)
    positions = np.arange(len(events))
    for _, rows in pd.Series(positions).groupby(events[learner_column].to_numpy()):
        group = events.iloc[rows.to_numpy()]
        history = LearnerHistory(group)
        for row, moment, topic in zip(rows, group[TIMESTAMP_COLUMN].to_numpy(), history.topics):
            values[row] = list(history.before(moment, topic).values())
    out = events.copy()
    out[list(HISTORY_FEATURES)] = values
    return out
