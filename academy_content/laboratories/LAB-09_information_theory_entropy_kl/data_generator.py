"""Deterministic data generator for LAB-09."""
from __future__ import annotations
import numpy as np


def generate_lab09_distributions() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = np.array([0.5, 0.25, 0.125, 0.125])
    q = np.array([0.25, 0.25, 0.25, 0.25])
    logits = np.array([[1000.0, 1002.0, 999.0], [-500.0, -500.0, -500.0]])
    targets = np.array([1, 0])
    return p, q, logits, targets
