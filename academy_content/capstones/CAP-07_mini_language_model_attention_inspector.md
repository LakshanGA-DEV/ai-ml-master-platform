# CAP-07 — Tiny Character-Level Transformer and Attention Inspector
**Difficulty:** Advanced | **Compute:** `cpu_core_optional_gpu` | **Topics:** D005, D011, D012, D013, D017, D055, D056, D057, D058, D060, D064

## 1. Real-World Problem Definition
Train a small character-level language model entirely from a permissively licensed or student-authored corpus. The model predicts the next character from prior context. The educational objective is to understand causal attention, optimization, evaluation leakage, and the limits of tiny generative models rather than to produce a commercially useful assistant. Document exact data rights and never include private personal messages without consent.

## 2. Functional Requirements
Implement character-to-ID and ID-to-character mappings; construct context windows without crossing document boundaries unless explicitly intended; implement learned embeddings, positional information, one causal multi-head attention block, a feed-forward block and output projection. Train with cross-entropy and a reproducible seed. Provide a sample generator with greedy and temperature-based decoding, and an inspector that displays attention weights for selected input tokens.

## 3. Nonfunctional Requirements
The baseline must be runnable on CPU using a tiny corpus and model (e.g. context<=64, width<=64, two attention heads). Optional GPU acceleration is separate and must not be required for grading. Save checkpoints with model configuration, tokenizer mapping, optimizer step and random state; report peak memory and tokens/sec. Never require paid APIs or download external model weights.

## 4. Architecture and Workflow Diagram
```text
Locally-owned text corpus -> document-aware split -> character vocabulary
 -> train/validation windows -> causal Transformer -> next-token CE
 -> checkpoint + model card -> held-out test perplexity
 -> sampling tool + attention inspector + ablation report
```
The evaluator loads an immutable test partition exactly once after architectural choices are frozen.

## 5. Data Structures and Algorithm Choices
Use an integer token-ID array, tensor batches shaped (B,T), embeddings (vocabulary,width), attention projections Q/K/V of dimension width, and a strictly upper-triangular causal mask. A stable softmax subtracts row-wise max logits. Attention score storage is O(B*heads*T²); note the memory consequence before enlarging context.

## 6. Required ML/DL Concepts and Mathematics
For each head, Attention(Q,K,V)=softmax(QKᵀ/sqrt(d_k)+mask)V. For causal masks, positions j>i receive negative infinity before softmax. Next-token objective is the mean of -log p(correct next token) over non-padding positions. Held-out perplexity is exp(mean cross-entropy), only with consistent tokenization and dataset. Demonstrate a manual shape trace through the block.

## 7. Dataset and Evaluation Plan
Use a documented corpus you are permitted to process; prefer student-authored text and a deterministic source-level partition to prevent near-duplicate leakage. Compare: (A) unigram baseline, (B) bigram baseline, (C) tiny Transformer. Track validation cross-entropy by step and select a checkpoint on validation only. Test exactly once with frozen settings. Inspect generation qualitatively, but do not substitute samples for quantitative comparison.

## 8. Implementation Milestones
1. Vocabulary + split + no-leakage tests.
2. Causal attention with unit tests and gradient check.
3. Training loop, checkpoint/restart and deterministic sampling.
4. Held-out evaluation, attention visualization, ablation and final model card. Require reproducible commands at each milestone.

## 9. Testing and Debugging Requirements
Unit tests must prove that changing future token IDs cannot affect earlier-position outputs, including with dropout disabled; rows of attention weights sum to one; masked future weights are zero; gradients are finite; saved-and-reloaded model predicts identical logits in evaluation mode; and tokenizer can round-trip every allowed character. A known toy batch should overfit before large training begins.

## 10. Performance and Reliability Criteria
All unit tests pass; val perplexity is compared against unigram/bigram baselines; test data never participates in tuning; deterministic generation matches across repeated same-seed CPU runs to documented numeric tolerance. Report CPU training steps/sec and peak memory on one specified machine. No invented state-of-the-art claim.

## 11. Independent Extension Tasks
Compare learned versus sinusoidal positional embeddings at fixed parameter budget. Implement a bounded KV-cache inference path and compare cached/un-cached generation outputs. Repeat with a slightly larger context and quantify O(T²) attention scaling; discuss what the attention visualization can and cannot establish about interpretability.

## 12. Grading Rubric
Correct causal attention and tests (30%); clean data rights/split and evaluation without leakage (25%); reproducible training, checkpoint and performance evidence (25%); analysis of baselines, memory, ablations and limitations (20%). Disqualify unverifiable results, future-token leakage, or unauthorized corpus ingestion.

