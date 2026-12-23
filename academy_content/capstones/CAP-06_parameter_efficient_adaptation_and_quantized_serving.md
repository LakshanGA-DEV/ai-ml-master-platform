# CAP-06 — Parameter-Efficient Adaptation (LoRA), Group-Wise Quantization & Controlled RAG-vs-FT Evaluation

## 1. Real-World Problem Definition
Adapting pretrained language models for enterprise structured extraction and domain QA requires navigating a four-way engineering trade-off: Zero/Few-Shot Prompting, Retrieval-Augmented Generation (RAG), Parameter-Efficient Fine-Tuning (LoRA), and Post-Training Weight Quantization (int8/int4). Teams routinely choose fine-tuning for rapidly changing facts (where RAG belongs) or evaluate quantized models only on perplexity while missing JSON-schema breakage.

## 2. Functional Requirements
- Pure-NumPy CPU-runnable LoRA linear layer ($W' = W_0 + \frac{\alpha}{r} B A$) with zero-init $B$, lossless merge-and-unmerge verification, and rank ablation ($r \in \{4, 8, 16, 32\}$).
- Group-wise symmetric/asymmetric int8 and int4 weight quantization (`group_size=32/64`) compared against naive per-tensor quantization on outlier-heavy weight matrices.
- Controlled evaluation harness comparing Prompting vs. Hybrid RAG vs. LoRA vs. Quantized LoRA on two task slices: (a) static structured format compliance and (b) dynamic changing facts.
- KV-cache VRAM & roofline latency/cost profiler computing exact break-even request volumes.

## 3. Nonfunctional Requirements
- Core LoRA, quantization, KV-cache math, and controlled benchmark verification run 100% on CPU (`cpu_core_optional_gpu`) with optional PyTorch/Apple Silicon extension mode.
- Merged LoRA outputs match unmerged adapter forward passes to `< 1e-6` max absolute error.

## 4. Architecture and Workflow Diagram
```text
[Controlled Benchmark: Static Schema + Dynamic Facts]
        |
        +---> [Prompting Baseline] -------------------------+
        +---> [Hybrid BM25+Dense RAG] ----------------------+---> [Controlled Evaluator]
        +---> [Rank-r LoRA Adapter -> Lossless Merge] ------+     (Schema F1, Fact Accuracy,
        +---> [Group-Wise Int4/Int8 Quantized Serving] -----+      VRAM, Latency, $/1k req)
```

## 5. Data Structures and Algorithm Choices
- **LoRA Parameterization:** Frozen base $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, trainable $A \sim \mathcal{N}(0, \sigma^2) \in \mathbb{R}^{r \times d_{\text{in}}}$, $B = 0 \in \mathbb{R}^{d_{\text{out}} \times r}$ so step-0 perturbation is identically zero.
- **Group-Wise Quantization:** Partition rows into blocks of size $g$, store per-group scale $s_k = \max(|w_k|) / q_{\max}$ so single weight outliers do not crush dynamic range across the whole matrix.
- **Roofline & KV-Cache Model:** Static weights + KV cache $2 L n_{\text{kv}} d_h T B \cdot b_{\text{bytes}}$ vs. memory-bandwidth-bound autoregressive decode throughput.

## 6. Required ML/DL Concepts and Mathematics
- **LoRA Parameter Ratio:** $\frac{r(d_{\text{in}} + d_{\text{out}})}{d_{\text{in}} d_{\text{out}}}$; for $d=4096, r=16$, trainable weights drop by $128\times$ ($0.78\%$).
- **Quantization Error:** Per-group int4 reduces worst-case uniform quantization MSE $\propto \Delta^2 / 12$ by isolating outlier channels into single groups.
- **Break-Even Cost:** Comparing fixed fine-tuning cost $C_{\text{FT}}$ + lower per-request token cost vs. zero-setup longer-prompt RAG cost across $N$ requests.

## 7. Dataset and Evaluation Plan
- **Benchmark:** Deterministic dual-slice evaluation suite (structured JSON extraction tasks + timestamped dynamic knowledge updates) with contamination check and multi-seed reporting.
- **Metrics:** Exact JSON-schema validity rate, task F1, dynamic-fact citation accuracy, quantization MSE, VRAM footprint (GB), throughput (tok/s), and $/1,000 requests.

## 8. Implementation Milestones
1. **M1:** Pure-NumPy LoRA forward/backward/merge core + unit tests verifying `< 1e-6` merge parity and rank-$r$ parameter counts.
2. **M2:** Per-tensor vs. group-wise int8/int4 quantizer + outlier-matrix MSE benchmark.
3. **M3:** KV-cache VRAM & decode roofline profiler with break-even cost calculator.
4. **M4:** Controlled RAG-vs-Prompting-vs-LoRA decision report with explicit failure modes.

## 9. Testing and Debugging Requirements
- Unit test proving zero-initialized $B$ yields exact identity with base weights at step 0.
- Unit test proving merged `W0 + (alpha/r) B @ A` matches unmerged forward pass within `1e-6`.
- Unit test proving group-wise int4 reduces MSE by `>= 50%` over per-tensor int4 on heavy-tailed weights.

## 10. Performance and Reliability Criteria
- All CPU verification tests pass in `< 15s` with deterministic seeds.
- Decision report explicitly documents when RAG beats fine-tuning (dynamic facts, citation traceability) and when LoRA beats prompting (high-volume strict format/latency).

## 11. Independent Extension Tasks
- Implement QLoRA-style NF4 (NormalFloat4) non-uniform quantile codebook and compare MSE against uniform int4 on Gaussian weights.
- Extend the profiler to compare Multi-Head Attention (MHA) vs. Grouped-Query Attention (GQA) KV-cache memory scaling.

## 12. Grading Rubric
| Dimension | Weight | Full Credit Criteria |
|---|---:|---|
| LoRA Core & Lossless Merge | 25% | Zero-init B, gradient flow, rank ablation, merged parity < 1e-6 |
| Group-Wise Quantization Analysis | 25% | >= 50% MSE reduction on outlier weights + task-level schema degradation check |
| KV-Cache & Cost Break-Even Profiler | 25% | Exact VRAM math, roofline latency estimate, matched-budget cost frontier |
| Controlled RAG-vs-FT Engineering Report | 25% | Fair baselines, dynamic-vs-static task separation, 100% passing test suite |
