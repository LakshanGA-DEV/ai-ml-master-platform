"""Learner-history features: no leakage, and training and recommendation agree."""

import unittest

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import HISTORY_FEATURES, LEARNER_ID_COLUMN, TARGET_COLUMN, TIMESTAMP_COLUMN, default_repo_root
from adaptive_ml_lab.graph import CurriculumDAG
from adaptive_ml_lab.history import LearnerHistory, add_history_features
from adaptive_ml_lab.ingestion import load_all_data
from adaptive_ml_lab.recommender import AdaptiveRecommender

COLUMNS = list(HISTORY_FEATURES)


class SpyPipeline:
    """Records the rows the recommender sends to the model."""

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self.frame = frame
        return np.full(len(frame), 0.5)


class TestHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_all_data(default_repo_root() / "data")
        events = cls.data.cleaned_events
        cls.learner = events[LEARNER_ID_COLUMN].iloc[0]
        cls.events = events[events[LEARNER_ID_COLUMN] == cls.learner].reset_index(drop=True)

    def test_first_session_has_neutral_history(self) -> None:
        self.assertTrue((self.events.loc[0, COLUMNS] == 0).all())

    def test_current_and_future_sessions_cannot_change_a_row(self) -> None:
        row = 30
        moment = self.events.loc[row, TIMESTAMP_COLUMN]
        changed = self.events.copy()
        later = changed[TIMESTAMP_COLUMN] >= moment
        changed.loc[later, TARGET_COLUMN] = 1 - changed.loc[later, TARGET_COLUMN]
        changed.loc[later, "post_session_quiz_score"] = 100.0
        changed.loc[later, "minutes_spent_in_session"] = 500.0
        rebuilt = add_history_features(changed, LEARNER_ID_COLUMN)
        np.testing.assert_array_equal(rebuilt.loc[row, COLUMNS], self.events.loc[row, COLUMNS])
        self.assertFalse(np.allclose(rebuilt.loc[row + 5, COLUMNS].astype(float), self.events.loc[row + 5, COLUMNS].astype(float)))

    def test_same_timestamp_sessions_do_not_see_each_other(self) -> None:
        pair = self.events.head(2).copy()
        pair[TIMESTAMP_COLUMN] = pair[TIMESTAMP_COLUMN].iloc[0]
        rebuilt = add_history_features(pair, LEARNER_ID_COLUMN)
        self.assertTrue((rebuilt[COLUMNS] == 0).all(axis=None))

    def test_past_sessions_are_shrunk_by_hand_calculation(self) -> None:
        events = self.events.head(1).copy()
        events[TARGET_COLUMN], events["topic_difficulty_1_to_5"] = 1, 3
        value = LearnerHistory(events).before(events[TIMESTAMP_COLUMN].iloc[0] + pd.Timedelta(days=1), "none")
        expected = 1 - 1 / (1 + np.exp(0.45 * 0.8))
        self.assertAlmostEqual(value["learner_ability"], expected / 6)

    def test_missing_optional_columns_are_neutral(self) -> None:
        bare = self.events.drop(columns=["post_session_quiz_score", "minutes_spent_in_session"])
        rebuilt = add_history_features(bare, LEARNER_ID_COLUMN)
        self.assertTrue((rebuilt[["learner_past_quiz", "topic_past_quiz", "learner_past_minutes"]] == 0).all(axis=None))

    def test_recommender_uses_the_same_features_as_training(self) -> None:
        dag = CurriculumDAG(set(self.data.lab_topics_56["topic_id"]), self.data.prerequisite_edges)
        spy = SpyPipeline()
        recommender = AdaptiveRecommender(self.data.catalog_400, self.data.lab_topics_56, dag, spy)
        row = self.events.loc[40]
        recommender.recommend(self.learner, self.events, as_of_ts=row[TIMESTAMP_COLUMN])
        served = spy.frame.set_index("topic_id").loc[row["topic_id"], COLUMNS].astype(float)
        np.testing.assert_allclose(served, row[COLUMNS].astype(float))


if __name__ == "__main__":
    unittest.main()
