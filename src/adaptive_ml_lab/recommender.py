"""Prerequisite-aware study recommender separating ML probabilities from explicit heuristics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import (
    DIFFICULTY_DURATION_MINUTES,
    HISTORY_FEATURES,
    LEARNER_ID_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    TOPIC_ID_COLUMN,
    RecommenderConfig,
)
from adaptive_ml_lab.graph import CurriculumDAG, TopicReadiness
from adaptive_ml_lab.history import LearnerHistory
from adaptive_ml_lab.modeling import TabularModelPipeline


def zpd_challenge_score(p_hat: float, p_star: float = 0.55, sigma: float = 0.22) -> float:
    """Unimodal Zone-of-Proximal-Development (ZPD) Gaussian kernel peaking at p_star.

    Prevents recommending impossibly hard topics (p_hat -> 0) or already-mastered topics (p_hat -> 1).
    """
    return float(np.exp(-((p_hat - p_star) ** 2) / (2.0 * sigma * sigma)))


def estimate_duration_minutes(base_difficulty: int) -> int:
    """Transparent pre-session effort heuristic (minutes) derived from topic base difficulty."""
    return int(DIFFICULTY_DURATION_MINUTES.get(int(base_difficulty), 35))


@dataclass(frozen=True)
class TopicRecommendation:
    """Structured recommendation item explicitly separating ML output from heuristics."""

    topic_id: str
    topic_name: str
    track: str
    base_difficulty: int
    topological_rank: int
    prereq_status: str
    study_mode_tag: str
    estimated_minutes: int
    learned_pass_probability: float | None  # ML model output (None for unmodeled 344 catalog topics)
    heuristic_zpd_score: float
    heuristic_unlock_centrality: float
    heuristic_recency_score: float
    composite_priority_score: float
    unmet_prerequisites: tuple[str, ...]
    explanation: str


def pack_time_budget_dp(
    candidates: list[TopicRecommendation],
    budget_minutes: int,
) -> tuple[list[TopicRecommendation], int, str | None]:
    """Exact 0/1 knapsack DP maximizing total composite score subject to sum(minutes) <= budget.

    Uses integer-scaled scores (1e6) with deterministic ordering by input candidate rank.
    Time complexity: O(|candidates| * budget_minutes).
    """
    if budget_minutes <= 0:
        return [], 0, f"Time budget ({budget_minutes} min) must be positive."

    eligible = [c for c in candidates if c.estimated_minutes <= budget_minutes]
    if not eligible:
        if not candidates:
            return [], 0, "No ready lab topics available to schedule."
        shortest = min(candidates, key=lambda c: (c.estimated_minutes, c.topological_rank, c.topic_id))
        return (
            [],
            0,
            f"Time budget ({budget_minutes} min) is smaller than the shortest ready topic "
            f"({shortest.topic_id}: {shortest.estimated_minutes} min).",
        )

    n = len(eligible)
    scale = 1_000_000
    weights = [c.estimated_minutes for c in eligible]
    values = [int(round(c.composite_priority_score * scale)) for c in eligible]

    # dp[i][b] = max score using first i items within budget b
    dp = [[0] * (budget_minutes + 1) for _ in range(n + 1)]
    keep = [[False] * (budget_minutes + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w = weights[i - 1]
        v = values[i - 1]
        for b in range(budget_minutes + 1):
            best_without = dp[i - 1][b]
            best_with = dp[i - 1][b - w] + v if w <= b else -1
            if best_with > best_without:
                dp[i][b] = best_with
                keep[i][b] = True
            else:
                dp[i][b] = best_without

    selected: list[TopicRecommendation] = []
    b = budget_minutes
    for i in range(n, 0, -1):
        if keep[i][b]:
            selected.append(eligible[i - 1])
            b -= weights[i - 1]

    # Deterministic display order: composite score desc, then topological rank, difficulty, topic_id
    selected.sort(
        key=lambda c: (-round(c.composite_priority_score, 8), c.topological_rank, c.base_difficulty, c.topic_id)
    )
    total_mins = sum(c.estimated_minutes for c in selected)
    return selected, total_mins, None


class AdaptiveRecommender:
    """Prerequisite-aware study recommender over the 400-topic catalog and 56-topic ML lab."""

    def __init__(
        self,
        catalog_400: pd.DataFrame,
        lab_topics_56: pd.DataFrame,
        dag: CurriculumDAG,
        pipeline: TabularModelPipeline,
        config: RecommenderConfig | None = None,
    ) -> None:
        self.catalog_400 = catalog_400.copy()
        self.lab_topics_56 = lab_topics_56.copy()
        self.dag = dag
        self.pipeline = pipeline
        self.config = config or RecommenderConfig()
        self.unlock_scores = dag.unlock_centrality()

    def _build_learner_state(
        self,
        learner_events: pd.DataFrame,
        as_of_ts: pd.Timestamp,
    ) -> tuple[dict[str, float], dict[str, int], dict[str, float], float | None, int, float | None, str, str]:
        """Extract strictly pre-session learner history prior to as_of_ts."""
        if learner_events.empty:
            return {}, {}, {}, None, 0, None, "coding", "laptop"

        hist = learner_events.loc[learner_events[TIMESTAMP_COLUMN] < as_of_ts].sort_values(
            [TIMESTAMP_COLUMN, "event_id"], kind="mergesort"
        )
        if hist.empty:
            return {}, {}, {}, None, 0, None, "coding", "laptop"

        topic_acc: dict[str, float] = {}
        topic_attempts: dict[str, int] = {}
        topic_days_since: dict[str, float] = {}
        for tid, grp in hist.groupby(TOPIC_ID_COLUMN):
            t_str = str(tid)
            topic_acc[t_str] = float(grp[TARGET_COLUMN].mean())
            topic_attempts[t_str] = int(len(grp))
            last_ts = pd.Timestamp(grp[TIMESTAMP_COLUMN].max())
            topic_days_since[t_str] = max(0.0, float((as_of_ts - last_ts).total_seconds() / 86400.0))

        overall_acc = float(hist[TARGET_COLUMN].mean())
        total_events = int(len(hist))
        conf_series = hist["confidence_before_session_1_to_5"].dropna()
        recent_conf = float(conf_series.iloc[-1]) if len(conf_series) > 0 else None
        fav_mode = str(hist["study_mode_planned"].mode().iloc[0])
        fav_device = str(hist["device"].mode().iloc[0])
        return topic_acc, topic_attempts, topic_days_since, overall_acc, total_events, recent_conf, fav_mode, fav_device

    def recommend(
        self,
        learner_id: str,
        events_history: pd.DataFrame,
        budget_minutes: int = 60,
        as_of_ts: pd.Timestamp | None = None,
        planned_study_mode: str | None = None,
        device: str | None = None,
        unmodeled_preview_limit: int = 5,
    ) -> dict[str, Any]:
        """Generate prerequisite-aware, time-budgeted recommendations with full explanation traces."""
        learner_df = (
            events_history.loc[events_history[LEARNER_ID_COLUMN] == learner_id].copy()
            if not events_history.empty
            else pd.DataFrame()
        )
        if as_of_ts is None:
            if not learner_df.empty:
                as_of_ts = pd.Timestamp(learner_df[TIMESTAMP_COLUMN].max()) + pd.Timedelta(days=1)
            elif not events_history.empty:
                as_of_ts = pd.Timestamp(events_history[TIMESTAMP_COLUMN].max()) + pd.Timedelta(days=1)
            else:
                as_of_ts = pd.Timestamp("2026-08-15 00:00:00")

        (
            topic_acc,
            topic_attempts,
            topic_days_since,
            overall_acc,
            total_events,
            recent_conf,
            fav_mode,
            fav_device,
        ) = self._build_learner_state(learner_df, as_of_ts)

        mode = planned_study_mode or fav_mode
        dev = device or fav_device
        is_cold_start_learner = total_events == 0

        # Build pre-session feature rows for all 56 lab topics
        candidate_rows: list[dict[str, Any]] = []
        readiness_map: dict[str, TopicReadiness] = {}

        for _, row in self.lab_topics_56.iterrows():
            tid = str(row[TOPIC_ID_COLUMN])
            readiness = self.dag.evaluate_readiness(
                tid,
                learner_topic_accuracy=topic_acc,
                ready_threshold=self.config.prereq_ready_threshold,
            )
            readiness_map[tid] = readiness

            prev_att = topic_attempts.get(tid, 0)
            prereqs = self.dag.prerequisites_of(tid)
            prereq_accs = [topic_acc[p] for p in prereqs if p in topic_acc]
            prereq_avg = float(np.mean(prereq_accs)) if prereq_accs else np.nan

            candidate_rows.append(
                {
                    "topic_id": tid,
                    "track": str(row["track"]),
                    "study_mode_planned": mode,
                    "device": dev,
                    "attempt_number_on_topic_before_session": prev_att + 1,
                    "prior_accuracy_on_topic": topic_acc.get(tid, np.nan),
                    "prior_accuracy_all_topics": overall_acc if overall_acc is not None else np.nan,
                    "days_since_last_topic_practice": topic_days_since.get(tid, np.nan),
                    "confidence_before_session_1_to_5": recent_conf if recent_conf is not None else np.nan,
                    "topic_difficulty_1_to_5": int(row["base_difficulty_1_to_5"]),
                    "prereq_avg_prior_accuracy": prereq_avg,
                    "learner_event_idx": total_events + 1,
                }
            )

        cand_df = pd.DataFrame(candidate_rows)
        if learner_df.empty:
            cand_df[list(HISTORY_FEATURES)] = 0.0
        else:
            history = LearnerHistory(
                learner_df.sort_values([TIMESTAMP_COLUMN, "event_id"], kind="mergesort")
            )
            cand_df[list(HISTORY_FEATURES)] = pd.DataFrame(
                [history.before(as_of_ts, tid) for tid in cand_df["topic_id"]], index=cand_df.index
            )
        # Learned probability estimates from the frozen calibrated ML pipeline
        p_hats = self.pipeline.predict_proba(cand_df)

        ready_recs: list[TopicRecommendation] = []
        blocked_recs: list[TopicRecommendation] = []

        for idx, row in self.lab_topics_56.iterrows():
            tid = str(row[TOPIC_ID_COLUMN])
            tname = str(row["topic_name"])
            track = str(row["track"])
            diff = int(row["base_difficulty_1_to_5"])
            topo_rank = self.dag.topological_rank[tid]
            readiness = readiness_map[tid]
            p_hat = float(p_hats[idx])

            zpd = zpd_challenge_score(p_hat, self.config.zpd_target_prob, self.config.zpd_sigma)
            unlock = float(self.unlock_scores[tid])

            days = topic_days_since.get(tid)
            prev_acc = topic_acc.get(tid)
            if days is None:
                recency = 0.50  # neutral baseline for unattempted topics
                study_tag = "new_topic"
                rev_bonus = 0.0
            else:
                recency = float(min(1.0, days / self.config.recency_horizon_days))
                if prev_acc is not None and prev_acc >= self.config.prereq_ready_threshold and days >= self.config.revision_min_days:
                    study_tag = "spaced_revision"
                    rev_bonus = self.config.revision_boost
                elif prev_acc is not None and prev_acc < self.config.prereq_ready_threshold:
                    study_tag = "remediation"
                    rev_bonus = 0.0
                else:
                    study_tag = "reinforcement"
                    rev_bonus = 0.0

            composite = (
                self.config.weight_zpd * zpd
                + self.config.weight_unlock * unlock
                + self.config.weight_recency * recency
                + rev_bonus
            )
            est_mins = estimate_duration_minutes(diff)

            if readiness.status == "known_ready":
                expl = (
                    f"[ML] Calibrated P(pass)={p_hat:.2f} | "
                    f"[Heuristics] ZPD={zpd:.2f}, unlock={unlock:.2f}, recency={recency:.2f}, "
                    f"mode={study_tag}, est={est_mins}m. Prerequisites satisfied."
                )
                ready_recs.append(
                    TopicRecommendation(
                        topic_id=tid,
                        topic_name=tname,
                        track=track,
                        base_difficulty=diff,
                        topological_rank=topo_rank,
                        prereq_status=readiness.status,
                        study_mode_tag=study_tag,
                        estimated_minutes=est_mins,
                        learned_pass_probability=p_hat,
                        heuristic_zpd_score=zpd,
                        heuristic_unlock_centrality=unlock,
                        heuristic_recency_score=recency,
                        composite_priority_score=float(composite),
                        unmet_prerequisites=(),
                        explanation=expl,
                    )
                )
            else:
                expl = (
                    f"Blocked by unmet prerequisite(s): {', '.join(readiness.unmet_prerequisites)}. "
                    f"[ML] Reference P(pass)={p_hat:.2f} (not scheduled until prerequisites pass >= "
                    f"{self.config.prereq_ready_threshold:.2f})."
                )
                blocked_recs.append(
                    TopicRecommendation(
                        topic_id=tid,
                        topic_name=tname,
                        track=track,
                        base_difficulty=diff,
                        topological_rank=topo_rank,
                        prereq_status=readiness.status,
                        study_mode_tag="blocked",
                        estimated_minutes=est_mins,
                        learned_pass_probability=p_hat,
                        heuristic_zpd_score=zpd,
                        heuristic_unlock_centrality=unlock,
                        heuristic_recency_score=recency,
                        composite_priority_score=0.0,
                        unmet_prerequisites=readiness.unmet_prerequisites,
                        explanation=expl,
                    )
                )

        # Deterministic ranking
        ready_recs.sort(
            key=lambda c: (-round(c.composite_priority_score, 8), c.topological_rank, c.base_difficulty, c.topic_id)
        )
        blocked_recs.sort(key=lambda c: (len(c.unmet_prerequisites), c.topological_rank, c.topic_id))

        packed_plan, total_minutes, budget_warning = pack_time_budget_dp(ready_recs, budget_minutes)

        # Explicitly separate the 344 unmodeled catalog topics (unknown_catalog_only)
        lab_set = set(self.lab_topics_56[TOPIC_ID_COLUMN])
        unmodeled_df = (
            self.catalog_400.loc[~self.catalog_400[TOPIC_ID_COLUMN].isin(lab_set)]
            .sort_values(["track", "relative_order", TOPIC_ID_COLUMN], kind="mergesort")
            .head(unmodeled_preview_limit)
        )
        unmodeled_queue = [
            {
                "topic_id": str(r[TOPIC_ID_COLUMN]),
                "topic_name": str(r["topic_name"]),
                "track": str(r["track"]),
                "relative_order": int(r["relative_order"]),
                "prereq_status": "unknown_catalog_only",
                "prereq_graph_coverage": "missing",
                "learned_pass_probability": None,
                "note": "No seed DAG edges or training logs exist; excluded from ML scoring.",
            }
            for _, r in unmodeled_df.iterrows()
        ]

        return {
            "learner_id": learner_id,
            "as_of_timestamp": str(as_of_ts),
            "is_cold_start_learner": is_cold_start_learner,
            "prior_events_count": total_events,
            "budget_minutes": int(budget_minutes),
            "scheduled_minutes": int(total_minutes),
            "budget_warning": budget_warning,
            "recommended_plan": [r.__dict__ for r in packed_plan],
            "top_ready_candidates": [r.__dict__ for r in ready_recs[:10]],
            "blocked_preview": [r.__dict__ for r in blocked_recs[:5]],
            "unmodeled_catalog_count": int(len(self.catalog_400) - len(lab_set)),
            "unmodeled_catalog_preview": unmodeled_queue,
        }


def run_demo_scenarios(
    recommender: AdaptiveRecommender,
    dev_events: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Run 3 deterministic, concrete learner scenarios with rule-by-rule justifications."""
    stats = (
        dev_events.groupby(LEARNER_ID_COLUMN)
        .agg(events=("event_id", "count"), pass_rate=(TARGET_COLUMN, "mean"))
        .reset_index()
        .sort_values(["pass_rate", LEARNER_ID_COLUMN])
    )
    struggling_id = str(stats.iloc[2][LEARNER_ID_COLUMN])
    advanced_id = str(stats.iloc[-2][LEARNER_ID_COLUMN])

    # Scenario 1: Brand-new cold-start learner
    s1 = recommender.recommend("NEW_LEARNER_001", dev_events, budget_minutes=60)
    s1["scenario_title"] = "Scenario 1: Brand-New Cold-Start Learner (0 prior events, 60-min budget)"

    # Scenario 2: Struggling intermediate learner
    s2_df = dev_events.loc[dev_events[LEARNER_ID_COLUMN] == struggling_id].sort_values(TIMESTAMP_COLUMN)
    mid_ts = pd.Timestamp(s2_df.iloc[len(s2_df) // 2][TIMESTAMP_COLUMN]) + pd.Timedelta(hours=1)
    s2 = recommender.recommend(struggling_id, dev_events, budget_minutes=75, as_of_ts=mid_ts)
    s2["scenario_title"] = f"Scenario 2: Struggling Intermediate Learner ({struggling_id}, mid-course, 75-min budget)"

    # Scenario 3: Advanced learner needing spaced revision (21 days after last session)
    s3_df = dev_events.loc[dev_events[LEARNER_ID_COLUMN] == advanced_id].sort_values(TIMESTAMP_COLUMN)
    rev_ts = pd.Timestamp(s3_df[TIMESTAMP_COLUMN].max()) + pd.Timedelta(days=21)
    s3 = recommender.recommend(advanced_id, dev_events, budget_minutes=60, as_of_ts=rev_ts)
    s3["scenario_title"] = f"Scenario 3: Advanced Learner Returning After 21 Days ({advanced_id}, 60-min budget)"

    return [s1, s2, s3]
