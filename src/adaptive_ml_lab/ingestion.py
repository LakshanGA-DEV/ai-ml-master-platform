"""Data ingestion, catalog validation, deduplication, and strictly-prior feature derivation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import (
    COHORT_COLUMN,
    EVENT_ID_COLUMN,
    LEARNER_ID_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    TOPIC_ID_COLUMN,
)
from adaptive_ml_lab.history import add_history_features


@dataclass(frozen=True)
class LoadedDataset:
    """Validated datasets loaded from offline CSV inputs."""

    catalog_400: pd.DataFrame
    lab_topics_56: pd.DataFrame
    prerequisite_edges: pd.DataFrame
    raw_events: pd.DataFrame
    cleaned_events: pd.DataFrame
    duplicate_rows_removed: int
    out_of_order_pairs_raw: int


def load_catalog(data_dir: Path) -> pd.DataFrame:
    """Load and validate the 400-topic authoritative curriculum catalog."""
    df = pd.read_csv(data_dir / "curriculum_400.csv")
    required = {"topic_id", "track", "topic_name", "relative_order"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"curriculum_400.csv missing columns: {sorted(missing_cols)}")
    if len(df) != 400 or df["topic_id"].nunique() != 400:
        raise ValueError(f"Expected 400 unique catalog topics, got {len(df)} rows / {df['topic_id'].nunique()} unique.")
    if df[["topic_id", "track", "topic_name", "relative_order"]].isna().any().any():
        raise ValueError("curriculum_400.csv contains unexpected missing values.")
    return df


def load_lab_topics(data_dir: Path, catalog_400: pd.DataFrame) -> pd.DataFrame:
    """Load and validate the 56-topic experimental lab subset against the 400-topic catalog."""
    df = pd.read_csv(data_dir / "lab_topics_56.csv")
    required = {"topic_id", "track", "topic_name", "base_difficulty_1_to_5"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"lab_topics_56.csv missing columns: {sorted(missing_cols)}")
    if len(df) != 56 or df["topic_id"].nunique() != 56:
        raise ValueError(f"Expected 56 unique lab topics, got {len(df)} rows / {df['topic_id'].nunique()} unique.")

    merged = df.merge(catalog_400, on="topic_id", how="left", suffixes=("_lab", "_cat"))
    if merged["track_cat"].isna().any():
        bad = merged.loc[merged["track_cat"].isna(), "topic_id"].tolist()
        raise ValueError(f"Lab topics not found in 400-topic catalog: {bad}")
    if (merged["track_lab"] != merged["track_cat"]).any():
        raise ValueError("Track mismatch between lab_topics_56.csv and curriculum_400.csv.")
    if (merged["topic_name_lab"] != merged["topic_name_cat"]).any():
        raise ValueError("Topic name mismatch between lab_topics_56.csv and curriculum_400.csv.")
    return df


def load_prerequisite_edges(data_dir: Path, lab_topics_56: pd.DataFrame) -> pd.DataFrame:
    """Load and validate the partial seed prerequisite edge list."""
    df = pd.read_csv(data_dir / "prerequisite_edges_seed.csv")
    required = {"prerequisite_topic_id", "dependent_topic_id"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"prerequisite_edges_seed.csv missing columns: {sorted(missing_cols)}")
    lab_ids = set(lab_topics_56["topic_id"])
    invalid_u = set(df["prerequisite_topic_id"]) - lab_ids
    invalid_v = set(df["dependent_topic_id"]) - lab_ids
    if invalid_u or invalid_v:
        raise ValueError(f"Edges reference topics outside lab_topics_56: u={invalid_u}, v={invalid_v}")
    if df.duplicated().any():
        raise ValueError("prerequisite_edges_seed.csv contains duplicate edges.")
    return df


def deduplicate_and_sort_events(raw_events: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Deduplicate exact event_id rows, reject conflicting duplicates, and sort chronologically."""
    ts_raw = pd.to_datetime(raw_events[TIMESTAMP_COLUMN], errors="raise")
    out_of_order_pairs = int((ts_raw.diff() < pd.Timedelta(0)).sum())

    dup_mask = raw_events.duplicated(subset=[EVENT_ID_COLUMN], keep=False)
    if dup_mask.any():
        dup_df = raw_events.loc[dup_mask]
        for eid, grp in dup_df.groupby(EVENT_ID_COLUMN):
            if grp.drop_duplicates().shape[0] > 1:
                raise ValueError(f"Conflicting duplicate rows found for event_id={eid}")

    dedup = raw_events.drop_duplicates(subset=[EVENT_ID_COLUMN], keep="first").copy()
    removed = int(len(raw_events) - len(dedup))

    dedup[TIMESTAMP_COLUMN] = pd.to_datetime(dedup[TIMESTAMP_COLUMN], errors="raise")
    dedup = dedup.sort_values([TIMESTAMP_COLUMN, EVENT_ID_COLUMN], kind="mergesort").reset_index(drop=True)
    return dedup, removed, out_of_order_pairs


def compute_strictly_prior_features(
    events: pd.DataFrame,
    catalog_400: pd.DataFrame,
    prerequisite_edges: pd.DataFrame,
) -> pd.DataFrame:
    """Join static catalog metadata and compute strictly pre-session historical features.

    All historical aggregates use ONLY events with timestamp strictly earlier than the
    current event for the same learner (zero same-timestamp or future leakage).
    """
    df = events.copy()
    df = df.sort_values([TIMESTAMP_COLUMN, EVENT_ID_COLUMN], kind="mergesort").reset_index(drop=True)

    # Static catalog track join (known before session)
    track_map = catalog_400.set_index(TOPIC_ID_COLUMN)["track"].to_dict()
    df["track"] = df[TOPIC_ID_COLUMN].map(track_map)

    # Strictly-prior learner event index (1-based)
    df["learner_event_idx"] = df.groupby(LEARNER_ID_COLUMN).cumcount() + 1

    # Direct prerequisites per topic
    prereq_map: dict[str, list[str]] = {}
    for _, row in prerequisite_edges.iterrows():
        prereq_map.setdefault(str(row["dependent_topic_id"]), []).append(str(row["prerequisite_topic_id"]))

    # Compute prereq_avg_prior_accuracy strictly from events with ts_prev < ts_curr
    prereq_avg = np.full(len(df), np.nan, dtype=float)
    for _, grp in df.groupby(LEARNER_ID_COLUMN, sort=False):
        # Track running (passes, attempts) per topic strictly before current timestamp
        topic_passes: dict[str, int] = {}
        topic_counts: dict[str, int] = {}

        indices = grp.index.to_numpy()
        topics = grp[TOPIC_ID_COLUMN].to_numpy()
        timestamps = grp[TIMESTAMP_COLUMN].to_numpy()
        outcomes = grp[TARGET_COLUMN].to_numpy()

        # Process in timestamp blocks so simultaneous events cannot leak into each other
        i = 0
        n = len(indices)
        while i < n:
            j = i
            while j < n and timestamps[j] == timestamps[i]:
                j += 1
            # Query state strictly before timestamps[i]
            for k in range(i, j):
                t = str(topics[k])
                prereqs = prereq_map.get(t, [])
                if prereqs:
                    accs = [
                        topic_passes[p] / topic_counts[p]
                        for p in prereqs
                        if topic_counts.get(p, 0) > 0
                    ]
                    if accs:
                        prereq_avg[indices[k]] = float(np.mean(accs))
            # Update state AFTER querying this timestamp block
            for k in range(i, j):
                t = str(topics[k])
                topic_passes[t] = topic_passes.get(t, 0) + int(outcomes[k])
                topic_counts[t] = topic_counts.get(t, 0) + 1
            i = j

    df["prereq_avg_prior_accuracy"] = prereq_avg
    return add_history_features(df, LEARNER_ID_COLUMN)


def load_all_data(data_dir: Path) -> LoadedDataset:
    """Load, validate, deduplicate, sort, and enrich all offline datasets."""
    catalog_400 = load_catalog(data_dir)
    lab_topics_56 = load_lab_topics(data_dir, catalog_400)
    edges = load_prerequisite_edges(data_dir, lab_topics_56)
    raw_events = pd.read_csv(data_dir / "synthetic_learning_events.csv")

    lab_ids = set(lab_topics_56[TOPIC_ID_COLUMN])
    unknown_topics = set(raw_events[TOPIC_ID_COLUMN]) - lab_ids
    if unknown_topics:
        raise ValueError(f"Events reference topics outside lab_topics_56: {sorted(unknown_topics)}")
    if not set(raw_events[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(f"Target {TARGET_COLUMN} must be binary 0/1.")

    cleaned, removed, out_of_order = deduplicate_and_sort_events(raw_events)
    cleaned = compute_strictly_prior_features(cleaned, catalog_400, edges)

    # Verify cohort column exists
    if COHORT_COLUMN not in cleaned.columns:
        raise ValueError(f"Missing required column: {COHORT_COLUMN}")

    return LoadedDataset(
        catalog_400=catalog_400,
        lab_topics_56=lab_topics_56,
        prerequisite_edges=edges,
        raw_events=raw_events,
        cleaned_events=cleaned,
        duplicate_rows_removed=removed,
        out_of_order_pairs_raw=out_of_order,
    )
