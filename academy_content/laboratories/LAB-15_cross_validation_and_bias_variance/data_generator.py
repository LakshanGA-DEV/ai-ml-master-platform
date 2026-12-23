"""Deterministic data generator for LAB-15."""
from __future__ import annotations
import numpy as np


def generate_lab15_groups(n_groups: int = 10, rows_per_group: int = 5) -> np.ndarray:
    return np.repeat(np.arange(n_groups), rows_per_group)
