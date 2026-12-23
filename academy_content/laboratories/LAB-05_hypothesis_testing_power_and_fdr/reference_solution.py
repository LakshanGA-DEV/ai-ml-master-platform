"""Reference solution for LAB-05: Welch t-test, Power Analysis & BH FDR."""
from __future__ import annotations
import math
import numpy as np
from scipy.stats import norm, t as student_t


def welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se2 = va / na + vb / nb
    t_stat = float((b.mean() - a.mean()) / math.sqrt(se2))
    df = (se2 ** 2) / (((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1))
    pval = float(2.0 * student_t.sf(abs(t_stat), df))
    return t_stat, float(df), pval


def required_sample_size_per_arm(sigma: float, mde: float, alpha: float = 0.05, power: float = 0.80) -> int:
    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    z_b = float(norm.ppf(power))
    return int(math.ceil(2.0 * ((z_a + z_b) ** 2) * (sigma ** 2) / (mde ** 2)))


def benjamini_hochberg_reject(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    p_sorted = p[order]
    thresholds = (np.arange(1, m + 1) / m) * q
    passed = np.where(p_sorted <= thresholds)[0]
    rejected = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        k_max = int(passed[-1])
        rejected[order[: k_max + 1]] = True
    return rejected
