"""Deterministic data generator for LAB-02."""
from __future__ import annotations
import numpy as np
import pandas as pd


def generate_lab02_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_entities = 12
    n_days = 10
    rows = []
    cats_train = ["starter", "pro", "enterprise"]
    base_date = pd.Timestamp("2025-01-01")
    for e in range(n_entities):
        cat = cats_train[e % len(cats_train)]
        for d in range(n_days):
            ts = base_date + pd.Timedelta(days=d)
            val = float(np.round(10.0 + 2.0 * e + 0.5 * d + rng.normal(0.0, 1.0), 4))
            spend = float(np.round(100.0 + 15.0 * e + rng.normal(0.0, 5.0), 4))
            # Introduce unseen category strictly in future window
            row_cat = "vip_unseen" if (d >= 7 and e == 0) else cat
            y = int((val + 0.05 * spend + rng.normal(0, 2.0)) > 26.0)
            rows.append(
                {
                    "entity_id": f"E{e:02d}",
                    "event_date": ts,
                    "plan_tier": row_cat,
                    "usage_score": np.nan if (d == 2 and e % 3 == 0) else val,
                    "monthly_spend": spend,
                    "const_feature": 7.0,
                    "churned": y,
                }
            )
    return pd.DataFrame(rows)
