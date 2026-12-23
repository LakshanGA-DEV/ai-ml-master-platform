# LAB-11: Schema Validation, Quarantine & Idempotent SQLite ETL

**Topics:** E026, E027, E032, E036 | **Compute Tier:** `cpu_only`

## Objectives
- Validate incoming JSON event batches against a strict Draft 2020-12 JSON Schema.
- Route malformed or out-of-range records to a dead-letter quarantine list without aborting valid rows.
- Implement atomic, idempotent SQLite upserts (`INSERT ... ON CONFLICT`) with rollback on constraint violations.

## Tasks
1. Complete `validate_and_split_events(records, schema)` in `starter.py`.
2. Complete `upsert_events_idempotent(conn, valid_records)` using parameterized SQL inside a single transaction.
3. Complete `atomic_batch_ingest(conn, records, schema)` with safe rollback on database errors.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Write quarantined events to an atomic temp-file-and-rename JSONL dead-letter log with SHA-256 digest.
