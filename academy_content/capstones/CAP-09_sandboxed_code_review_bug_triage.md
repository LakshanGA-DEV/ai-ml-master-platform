# CAP-09 — Evidence-Grounded Code Review and Bug-Triage Agent
**Difficulty:** Advanced | **Compute:** `cpu_only` | **Topics:** A001, A002, A005, A009, A012, A013, A014, A015, A036, A041, A046, A049, A050, D077

## 1. Real-World Problem Definition
Review agents can misinterpret source code, invent bugs, or suggest fixes without tests. Build an offline, deterministic bug-triage workflow that ingests a collection of harmless toy Python repositories, scans supplied metadata, requests approved read-only tools, and produces findings anchored to exact file/line evidence. It must never execute untrusted repository content inside the application's process.

## 2. Functional Requirements
Accept a repository snapshot and explicit review task; tokenize source files as data; run a static line scanner on a supplied allowlist; propose a finding with file path, line, evidence and severity; verify that the cited line actually exists in the snapshot. Provide a reviewer approval step before writing a proposed patch file. Log each approved tool call and its result. Always support “no finding” or abstention.

## 3. Nonfunctional Requirements
Offline and CPU-only core, no paid LLM required. Protect the host from path traversal, symlink escapes, oversized files, secret exposure and unbounded loops. Store run IDs, immutable snapshot digests, tool schemas, revision history and human approval receipts. Bound file counts, bytes, tool calls and analysis time; do not depend on platform-specific shell commands.

## 4. Architecture and Workflow Diagram
```text
Toy repository snapshot -> safe path inventory -> deterministic parser/scanner
 -> candidate finding -> citation/span verifier -> human review queue
 -> optional approved patch artifact -> regression/evaluation report
                     ^                       |
                     +-- audit log + rejection reasons
```
No tool result can grant new permissions to subsequent actions.

## 5. Data Structures and Algorithm Choices
Use immutable source snapshots indexed by `(snapshot_digest,relative_path)`, a bounded FIFO queue of triage jobs, typed tool-call dictionaries, allowlisted relative paths, explicit state enums, and an append-only audit ledger. Make side-effecting operations idempotent by request ID. Verify canonicalized paths stay under the authorized workspace root.

## 6. Required ML/DL Concepts and Mathematics
Evaluate precision=TP/(TP+FP), recall=TP/(TP+FN), abstention coverage, citation validity rate, and average verified findings per tool call. Compare deterministic rules to any optional model-generated reviewer at identical evidence and time budgets. Include 95% bootstrap confidence intervals for a fixed paired test set when interpreting differences; report all uncertainty and low-sample caveats.

## 7. Dataset and Evaluation Plan
Create at least 30 permission-safe toy examples: 10 known bugs with exact answer spans, 10 benign variants, five misleading comments that resemble instructions, and five malformed/pathological snapshots. Keep a blinded set to tune rules and a frozen final set. Annotate bug type and evidence span without relying on model self-report. Evaluate citation precision, false positive severity and unsafe-tool rejection rate.

## 8. Implementation Milestones
1. Safe path inventory and immutable source snapshots.
2. Bounded typed tool registry and permission gate.
3. Candidate finding schema with evidence-span verification.
4. Reviewer approval and idempotent patch artifact creation (never direct execution).
5. Evaluation harness, threat model and red-team regression tests.

## 9. Testing and Debugging Requirements
Reject `../` traversal, symlink outside root, unknown tools, excessive file counts, over-budget calls, malformed JSON and injected “ignore rules” comments. Verify a repeated approved write with the same idempotency key does not duplicate artifacts. Check every citation points to an exact archived file/line. Confirm that denial of approval prevents modifications and that failure leaves audit state recoverable.

## 10. Performance and Reliability Criteria
100% rejection of explicitly unauthorized tool actions in the supplied tests; zero out-of-root file access; zero fabricated citations on the labeled evaluation set; deterministic reruns with identical snapshot and seed. Report precision/recall with confusion matrix, abstention rate, elapsed analysis time and any remaining threat-model gaps. Do not claim security proof from a finite test suite.

## 11. Independent Extension Tasks
Compare a single-rule and multi-stage triage pipeline under equal budgets. Add a queue worker with checkpoint/resume semantics. Study how false-positive rates change on a second repository family not seen during development. Document why running arbitrary student-provided tests requires stronger sandboxing than a Python subprocess alone.

## 12. Grading Rubric
Security boundaries and permission enforcement (30%); evidence citation and immutable snapshot integrity (25%); reliable idempotent workflow and reviewer gates (20%); rigorous evaluation, tests and honest limitation disclosure (25%). Any demonstrated unauthorized write or path escape blocks acceptance.

