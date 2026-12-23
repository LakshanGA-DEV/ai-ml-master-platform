# LAB-34: Int4 Group-Wise Quantization & MHA vs GQA KV-Cache Budget

**Topics:** D073, D076 | **Compute Tier:** `cpu_only`

## Objectives
- Implement symmetric per-tensor and group-wise int4 weight quantization/dequantization.
- Prove group-wise quantization cuts MSE by `>= 50%` on heavy-tailed outlier weight matrices.
- Implement exact KV-cache memory budgeting comparing Multi-Head Attention (MHA) vs. Grouped-Query Attention (GQA).

## Tasks
1. Complete `quantize_per_tensor_int4(W)` and `quantize_groupwise_int4(W, group_size=16)` in `starter.py`.
2. Complete `kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch_size, bytes_per_elem=2)`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Add asymmetric zero-point quantization and measure MSE on ReLU-shifted activations.
