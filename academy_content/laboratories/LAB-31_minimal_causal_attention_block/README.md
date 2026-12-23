# LAB-31 — A CPU-only causal Transformer attention kernel

**Topics:** D056–D063. **Compute:** CPU only, standard library. **Time:** 120–150 minutes.

## Objectives
1. Implement numerically stable softmax by subtracting the maximum allowed score.
2. Implement scaled query-key attention with value aggregation, causal and padding masks.
3. Demonstrate that changing future **values** cannot affect an earlier causal output when Q/K are fixed.
4. Implement residual addition and per-token LayerNorm as prerequisites for a Transformer block.

## Contract
`attention(q,k,v,causal=True,key_valid=None)` uses `q` and `k` lists of equal-width vectors and `v` value vectors; for causal self-attention it requires `len(q)==len(k)`. A false `key_valid` position never contributes. If all keys are masked for a query, reject the request instead of dividing by zero or producing NaN.

## Work
Fill TODOs in `starter.py`, then run `python3 -m unittest test_lab.py -v`. The reference uses no GPU framework and no untrusted code execution. Check that each probability row sums to 1, all masked weights are exactly zero, and all outputs are finite.

## Numerical check
With q=k=[[1,0],[0,1]], values [[2],[8]], causal output at t=0 must be 2, because only the first key is visible. Without causality, the same query mixes values by softmax of scaled scores.

## Extensions and limitations
Add separate heads and a two-layer feed-forward network; compare memory of the full T×T score matrix to causal streaming. The lab is a transparent attention kernel, **not** a pretrained language model or proof of generation quality.
