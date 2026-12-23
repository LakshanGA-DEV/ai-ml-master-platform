"""Starter code for LAB-40: Single vs Multi-Agent Eval & Citation Provenance."""
from __future__ import annotations
import numpy as np

def paired_bootstrap_ci(scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    raise NotImplementedError("Implement paired_bootstrap_ci")

def evaluate_citation_grounding(claims: list[dict], sources: dict[str, str]) -> float:
    raise NotImplementedError("Implement evaluate_citation_grounding")

def compare_agent_architectures(single_runs: list[dict], multi_runs: list[dict]) -> dict:
    raise NotImplementedError("Implement compare_agent_architectures")
