# LAB-29: Scaled Dot-Product Attention & Causal Masking From Scratch
- **Lab ID**: `LAB-29` | **Topics**: `D056`, `D057`, `X014`, `E014` | **Compute**: `cpu_core_optional_gpu` (~45 min)
- **Prerequisites**: `E014`, `X014`, `X018`, `D005`

## Objectives
1. Implement `scaled_dot_product_attention(Q, K, V, causal=False)` in pure NumPy.
2. Verify why dividing by `sqrt(d_k)` prevents softmax saturation as head dimension `d_k` grows.
3. Verify strict causal masking: position `t` must have **zero** attention weight on any future token `j > t`.

## Extension Challenges
- Extend to Multi-Head Attention splitting `d_model` across `H` heads and concatenating outputs.
- Verify causal invariance: mutating token `V[t+1]` must leave output `O[t]` bit-for-bit identical.
