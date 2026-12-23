# LAB-40: Controlled Single-Agent vs Multi-Agent Evaluation & Provenance

**Topics:** A060, A064, E078 | **Compute Tier:** `cpu_only`

## Objectives
- Evaluate single-agent vs. multi-agent trajectories on identical tasks using paired bootstrap 95% CIs and token-adjusted cost efficiency.
- Verify claim-level citation provenance against retrieved source spans.

## Tasks
1. Complete `paired_bootstrap_ci(scores_a, scores_b, n_boot=500, seed=42)` in `starter.py`.
2. Complete `evaluate_citation_grounding(claims, sources)` and `compare_agent_architectures(single_runs, multi_runs)`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Add a Pareto-dominance check flagging when multi-agent accuracy gain fails to justify its marginal token cost.
