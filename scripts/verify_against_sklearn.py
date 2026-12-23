"""Optional independent reference-metric verification (requires scikit-learn).

No scikit-learn is required to run the application; this script is deliberately
kept outside the application dependency list. Rebuilds all frozen models from
source and compares its final-holdout metrics with independent sklearn metrics.
Run: PYTHONPATH=src python scripts/verify_against_sklearn.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from adaptive_ml_lab.cli import train_and_freeze_models
from adaptive_ml_lab.config import TARGET_COLUMN, default_repo_root
from adaptive_ml_lab.ingestion import load_all_data


def main() -> int:
    root = default_repo_root()
    summary = json.loads((root / 'outputs/reports/evaluation_summary.json').read_text())
    data = load_all_data(root / 'data')
    frozen = train_and_freeze_models(data.cleaned_events)
    assert frozen.champion_name == summary['selected_champion_from_dev']
    test = frozen.partitions.test_final
    y = test[TARGET_COLUMN].to_numpy(dtype=int)
    results = {}
    for name, pipeline in frozen.pipelines.items():
        p = pipeline.predict_proba(test)
        ref = {
            'roc_auc': float(roc_auc_score(y, p)),
            'pr_auc': float(average_precision_score(y, p)),
            'brier_score': float(brier_score_loss(y, p)),
            'log_loss': float(log_loss(y, p)),
            'f1_050': float(f1_score(y, p >= 0.5)),
        }
        reported = summary['test_final_metrics'][name]
        for k in ('roc_auc', 'pr_auc', 'brier_score', 'log_loss'):
            if not np.isclose(ref[k], reported[k], atol=2e-10, rtol=1e-10):
                raise AssertionError(f'{name}.{k}: sklearn={ref[k]} vs report={reported[k]}')
        if not np.isclose(ref['f1_050'], reported['at_050']['f1'], atol=2e-10, rtol=1e-10):
            raise AssertionError(f'{name}.f1_050 disagrees with reported F1')
        results[name] = ref
    dest = root / 'outputs/reports/reference_metrics.json'
    dest.write_text(json.dumps({'reference_library': 'scikit-learn', 'champion': frozen.champion_name,
                                'models': results}, indent=2) + '\n')
    print(f'PASS: {len(results)} model variants matched scikit-learn ROC-AUC, average precision, Brier, log-loss, F1.')
    print(f'Champion: {frozen.champion_name}')
    print(f'Results saved to {dest}')
    return 0

if __name__ == '__main__':
    sys.exit(main())
