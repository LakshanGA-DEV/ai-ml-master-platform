# LAB-23 — Momentum, AdamW and Reproducible Optimization
**Topics:** D015, D016, D017, D018, D019 | **Compute:** CPU only | **Duration:** 70 minutes

## Objective
Implement a scalar SGD step, momentum step and AdamW step; understand bias correction and decoupled weight decay. Test each update deterministically against a hand calculation.

## Tasks
1. Write SGD update `w - lr*g`.
2. Implement momentum velocity and updated weight from `(w,v,g,lr,mu)`.
3. Implement AdamW with `(m,v,t)` state, corrected moments and decoupled decay; do **not** fold `weight_decay*w` into the gradient estimate.
4. Check first-step behavior on `w=10,g=2,lr=0.1,weight_decay=0.01` and compare the update with weight decay disabled.
5. Run `python3 -m unittest test_lab.py -v`. The starter intentionally fails until you implement its TODOs.

## Extension
Optimize `(w-3)^2` from two initializations, plot loss vs optimizer step, and compare methods at equal gradient evaluations. Show how zero/large learning rates affect convergence.
