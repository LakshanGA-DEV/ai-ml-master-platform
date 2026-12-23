# LAB-33: LoRA Low-Rank Adapter, Zero-Init Invariant & Lossless Merge

**Topics:** D072, X023 | **Compute Tier:** `cpu_only`

## Objectives
- Implement a pure-NumPy `LoRALinear` layer: $y = x W_0^T + \frac{\alpha}{r} x A^T B^T$.
- Verify step-0 zero-init $B$ produces exact identity with the frozen base matrix $W_0$.
- Implement exact lossless weight merging $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ matching unmerged inference to $< 10^{-10}$.

## Tasks
1. Complete `LoRALinear` (`forward`, `backward`, `merge_weights`, `trainable_param_count`) in `starter.py`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Implement adapter unmerging (`unmerge_weights`) to hot-swap multiple domain LoRA adapters onto one base model.
