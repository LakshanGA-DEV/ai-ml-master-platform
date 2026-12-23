# CAP-08 — Verifiable Citation-Grounded Scientific Literature RAG System
**Difficulty:** Advanced | **Compute:** `cpu_only` | **Topics:** `D073`, `D074`, `A027`, `A008`, `E014`, `E027`, `M067`

## 1. Real-World Problem Definition
Standard retrieval-augmented generation frequently hallucinates citations or retrieves irrelevant chunks. Build an offline, deterministic hybrid retrieval and citation-verification RAG workbench over a local corpus of technical abstracts that measures retrieval quality (Recall@k, MRR, NDCG@10) and enforces strict source-grounding and abstention when evidence is missing.

## 2. Functional Requirements
- Chunk technical documents with configurable overlap and stable chunk IDs.
- Build a hybrid retriever combining BM25 lexical scoring with normalized dense TF-IDF/SVD vector cosine similarity via Reciprocal Rank Fusion (RRF).
- Assemble citation-grounded extractive/structured answers with verbatim span verification and explicit abstention when top retrieval score falls below threshold.

## 3. Nonfunctional Requirements
- Fully offline CPU execution with zero external LLM API keys required for retrieval, verification, and testing.
- Sub-100ms query latency on 2,000 indexed chunks; deterministic rankings.

## 4. Architecture and Workflow Diagram
```text
Local Corpus -> Chunker (stable IDs) -> [BM25 Index + Dense SVD Index] -> RRF Fusion
   -> Abstention Gate -> Extractive Citation Grounder -> Span Verifier -> Eval Harness (Recall@k, MRR)
```

## 5. Data Structures and Algorithm Choices
- Inverted index (`dict[token, list[(doc_id, tf)]]`) for $O(\text{postings})$ BM25 lookup; L2-normalized float32 matrix for vectorized cosine similarity; min-heap top-k selection.

## 6. Required ML/DL Concepts and Mathematics
- BM25 IDF/TF saturation formula, cosine similarity, truncated SVD latent semantic space, Reciprocal Rank Fusion:
  $$\text{RRF}(d) = \sum_{r} \frac{1}{60 + \text{rank}_r(d)}$$
  plus Recall@k, MRR, and NDCG@k.

## 7. Dataset and Evaluation Plan
- Local synthetic/open scientific abstract benchmark with 100 labeled `(query, gold_chunk_ids, answerable_bool)` evaluation pairs including 20 unanswerable abstention traps.
- Run chunk-size and BM25-vs-Dense-vs-Hybrid ablations.

## 8. Implementation Milestones
1. Chunker + inverted BM25 index + unit tests.
2. Dense SVD embeddings + RRF hybrid fusion + Recall@5/MRR/NDCG@10 harness.
3. Span-level citation verifier + unanswerable abstention precision/recall audit.

## 9. Testing and Debugging Requirements
- Automated tests verifying deterministic top-k ties, exact verbatim substring citation presence, and refusal on out-of-corpus queries.

## 10. Performance and Reliability Criteria
- Hybrid RRF beats single-modality baseline on Recall@5 or reports exact trade-off; 0 fabricated citations (`100%` verbatim span verification).

## 11. Independent Extension Tasks
- Add cross-encoder-style pairwise reranking features and compare latency vs. NDCG@10.
- Inject adversarial contradictory passages and test conflict-flagging behavior.

## 12. Grading Rubric
- **Retrieval Engineering (30%)**: Clean BM25, dense index, RRF fusion, and ablation evidence.
- **Citation Grounding & Abstention (30%)**: Verbatim verification and unanswerable query handling.
- **Evaluation Rigor (20%)**: Reproducible Recall@k, MRR, NDCG@10, and latency benchmarks.
- **Code Quality & Tests (20%)**: Modular architecture, schema validation, and passing tests.
