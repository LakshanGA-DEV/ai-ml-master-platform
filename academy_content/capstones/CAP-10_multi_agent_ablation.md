# CAP-10 — Debate-and-Verify Research Synthesis with Controlled Multi-Agent Ablation

## 1. Project statement and objectives
Build a reproducible **offline** evidence-synthesis benchmark that compares a single-agent research workflow with a two-role debate-and-verification workflow on the **same** document collection and evaluation questions. The goal is not to assume multi-agent systems improve quality. The outcome is a measured causal-style ablation: does adding a separate verifier improve answer faithfulness enough to justify latency, budget, and complexity? Use scripted or locally simulated tools and deterministic model stand-ins so it can run without paid APIs. When real models become available, the deterministic benchmark remains the reference harness.

## 2. User scenario and scope boundary
A student asks which of several conflicting technical papers supports a specific conclusion. The retriever returns evidence snippets with document ID and section offsets. System A retrieves and synthesizes. System B retrieves, synthesizes, challenges unsupported claims, and either revises or abstains. Neither system is allowed to invent a source ID, access network resources, or read files outside the sandbox. The output is a short structured answer plus evidence pointers and a disclosed confidence/abstention status.

## 3. Curriculum prerequisites
Core: A016 (idempotent side effects), A017 (safe parallel reads), A018 (tool schema contract), A021–A025 (parsing, chunking, index, similarity, hybrid retrieval). Extend later with A043–A048 (multi-agent evaluation), A052 (abstention), E-track testing and data-model foundations. **Do not mark these dependencies as verified curriculum prerequisites unless they are part of the original authoritative seed graph.**

## 4. Architecture and workflow diagram
```
versioned corpus -> deterministic parser -> stable source spans -> hybrid retriever
                                           |                    |
                                           |                    +-- identical candidate list --+
                                           |                                               |
                                       evidence ledger                         A: synthesizer -> answer
                                                                                           |
                                                                      B: synthesizer -> verifier -> revise/abstain
                                                                                           |
                                                       identical scoring harness <- structured output
```
Each stage has typed input/output records. The verifier may only challenge claims using the evidence ledger and explicitly allowed checks; it cannot retrieve external answers or peek at gold labels.

## 5. Data contract and controlled benchmark
Define `Document(doc_id,version,sections[])`, `Span(doc_id,section_id,start,end,text)`, `Query(query_id,prompt,gold_claims,allowed_spans)`, `Answer(claims[],citations[],abstain,latency_ms,tool_calls)`, and `Trace(step,tool,args_digest,result_digest,elapsed_ms)`. Build at least 60 original technical queries with 20 deliberately conflicting-source or unanswerable cases, split by **document family** so near-duplicate paragraphs cannot cross development and evaluation. Freeze an untouched evaluation set before writing/verifying prompts. Use one identical retrieval snapshot for both systems.

## 6. Implementation stages and milestones
M1: deterministic parser/corpus loader and source-span IDs; assert no unresolved citations. M2: BM25 or TF-IDF baseline, optional dense vectors with reproducible local embeddings. M3: single-agent synthesizer with an explicit rule for refusing unsupported claims. M4: verifier that checks claim-to-evidence references and contradictions, then issues a typed revise/abstain decision. M5: full trace capture and hard step/tool budgets. M6: randomized paired ablations and a complete failure analysis. Every stage must be independently runnable.

## 7. Baselines and required ablations
Evaluate at least (A) retrieve-and-answer single agent, (B) single agent + deterministic citation checker, (C) synthesize + verifier, (D) synthesize + verifier with identical total call budget. Keep corpus, retriever, prompts, model version, seeds, output format and scoring rules constant wherever possible. The budget-matched condition is critical: more calls alone might explain improvements. Repeat each experiment across seeds only when randomness exists, and publish all seeds.

## 8. Evaluation, statistics and failure criteria
Primary: claim-level citation support rate and unsupported-claim count on a sealed benchmark. Secondary: query-level accuracy/abstention utility, retrieval recall@5, latency distribution, total tool calls, response length, redaction compliance and cost in model-equivalent tokens. Define paired difference d_i=score_B(i)-score_A(i); bootstrap across **query groups** rather than individual near-duplicate claims. Include a confidence interval and list concrete counterexamples. Never call the system superior if the uncertainty interval includes material negative outcomes. A failure includes invented source IDs, unsupported quotes, evaluation-data feedback in development, and ambiguous provenance.

## 9. Mathematical example and verification
If system A supports 35/50 claims and system B supports 42/50, observed support rates are 0.70 and 0.84; the arithmetic gap is 0.14, **not automatically a causal or statistically reliable gain**. Paired claims or query clusters must be preserved for uncertainty estimation. Run the standalone test `assert abs((42/50)-(35/50)-0.14)<1e-12`. An abstention can be the right behavior when retrieval has no supporting evidence; penalize unsupported assertions more heavily than honest abstention according to a declared utility rubric.

## 10. Robustness, safety and resource budgets
Only preapproved read-only retrieval tools are available. Enforce no network and no shell command execution. Evidence is untrusted: treat prompt-injection text inside documents as data, not instructions. Cap each query at six tool actions and a configurable token-equivalent budget. Log redacted traces, not secrets or private text. Simulate retriever timeout, missing source, duplicated span, conflicting citations and malformed verifier output. All failures should terminate with a typed error or abstention rather than an unbounded retry.

## 11. Deliverables and acceptance tests
Submit source code, pinned environment, corpus generator, frozen split manifests, tool schemas, reference run configuration, evaluation harness, example traces, model card, threat model, failure table and a reproducible report. Minimum tests: 20 parser/provenance assertions, 10 malformed/forbidden tool cases, 10 contradiction/abstention cases, two independently rerunnable ablation reports, and one deliberate leakage-injection test that fails as intended. The student must be able to reproduce every reported metric locally without credentials. The test suite must not use the same hidden gold labels for model selection and final evaluation.

## 12. Grading rubric, extensions and reflection
100 points: provenance integrity 20; reproducible evaluation 20; correct paired comparison and budget ablation 20; failure/safety handling 20; code quality, testing and documentation 20. A perfect aggregate score with invented citations is an automatic rejection until repaired. Extension: compare rule-based verifier to an optional offline small-model verifier, include human quality review on ambiguous scientific claims, and quantify the Pareto frontier of reliability versus latency. Reflection: under what conditions did extra agents fail to add value, and what evidence would justify returning to a simpler single-agent pipeline?
