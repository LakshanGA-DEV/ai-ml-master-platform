"""User-directed, development-only feature ablation. No final evaluation."""

from pathlib import Path
import hashlib
import time

import numpy as np
from adaptive_ml_lab.config import TARGET_COLUMN
from adaptive_ml_lab.evaluation import compute_all_metrics
from adaptive_ml_lab.features import TabularPreprocessor
from adaptive_ml_lab.ingestion import load_all_data
from adaptive_ml_lab.modeling import L2LogisticRegression, PlattCalibrator
from adaptive_ml_lab.splits import create_partitions
from .store import ROOT, digest, require


def additions(frame):
    # Contract: all three fields are known before the session starts.
    attempts = frame["attempt_number_on_topic_before_session"].fillna(1).clip(lower=1)
    days = frame["days_since_last_topic_practice"].fillna(0).clip(lower=0)
    difficulty = frame["topic_difficulty_1_to_5"].fillna(3)
    return np.column_stack([np.log(attempts), np.log1p(days), (difficulty - 3) ** 2])


def development(reg):
    require(reg in (0.5, 2, 10, 25), "Unsupported regularization")
    start = time.perf_counter()
    partitions = create_partitions(load_all_data(ROOT / "data").cleaned_events)
    train, cal, sel = (
        partitions.dev_spring.iloc[idx]
        for idx in (
            partitions.dev_train_idx,
            partitions.dev_cal_idx,
            partitions.dev_select_idx,
        )
    )
    pre = TabularPreprocessor()
    base = [
        pre.fit_transform(train, train[TARGET_COLUMN].to_numpy()),
        pre.transform(cal),
        pre.transform(sel),
    ]
    ext = [np.column_stack([x, additions(f)]) for x, f in zip(base, (train, cal, sel))]
    metrics = {}
    for name, (training, calibration, selection) in [
        ("linear", base),
        ("nonlinear_terms", ext),
    ]:
        model = L2LogisticRegression(l2_reg=reg).fit(
            training, train[TARGET_COLUMN].to_numpy()
        )
        calibrator = PlattCalibrator().fit(
            model.predict_proba(calibration), cal[TARGET_COLUMN].to_numpy()
        )
        pred = calibrator.transform(model.predict_proba(selection))
        metrics[name] = compute_all_metrics(sel[TARGET_COLUMN].to_numpy(), pred)
    winner = min(metrics, key=lambda k: metrics[k]["brier_score"])
    return dict(
        origin="Spring DEV_SELECT • exploratory development comparison",
        manifest=dict(
            protocol="development-ablation/1",
            seed=42,
            candidate=winner,
            regularization=reg,
            data_hashes={
                "spring_rows": digest(partitions.dev_spring.event_id.tolist())
            },
            implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
        metrics=metrics,
        development_only=True,
        training_seconds=time.perf_counter() - start,
    )
