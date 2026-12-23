"""Master validator runner + full-package SHA-256 manifest generator & verifier."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from validate_catalog_and_graph import validate_catalog_and_graph
from validate_lessons_and_assessments import validate_lessons_and_assessments
from validate_math_and_labs import validate_math_and_labs


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_checksums(academy_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 digest of EVERY release file in academy/ except manifest.json itself."""
    recorded: dict[str, str] = manifest.get("file_checksums_sha256", {})
    actual_files = sorted(
        p.relative_to(academy_root).as_posix()
        for p in academy_root.rglob("*")
        if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    errors: list[str] = []
    missing_in_manifest = sorted(set(actual_files) - set(recorded.keys()))
    extra_in_manifest = sorted(set(recorded.keys()) - set(actual_files))
    if missing_in_manifest:
        errors.append(f"Unhashed files missing from manifest: {missing_in_manifest[:10]}")
    if extra_in_manifest:
        errors.append(f"Manifest references nonexistent files: {extra_in_manifest[:10]}")

    mismatched = []
    for rel in actual_files:
        if rel in recorded and _sha256_file(academy_root / rel) != recorded[rel]:
            mismatched.append(rel)
    if mismatched:
        errors.append(f"SHA-256 mismatch on files: {mismatched[:10]}")

    return {
        "passed": len(errors) == 0,
        "total_release_files_hashed_and_verified": len(actual_files),
        "errors": errors,
    }


def run_all(academy_root: Path, authoritative_csv: Path | None = None) -> dict[str, Any]:
    r1 = validate_catalog_and_graph(academy_root, authoritative_csv=authoritative_csv)
    r2 = validate_lessons_and_assessments(academy_root)
    r3 = validate_math_and_labs(academy_root)

    completed_lesson_ids: list[str] = []
    for lf in sorted((academy_root / "lessons" / "json").glob("*.json")):
        for item in json.loads(lf.read_text(encoding="utf-8")):
            completed_lesson_ids.append(item["topic_id"])
    completed_lesson_ids.sort()

    completed_lab_ids = sorted(
        p.name.split("_")[0] for p in (academy_root / "laboratories").glob("LAB-*") if p.is_dir()
    )
    completed_capstone_ids = sorted(
        p.stem.split("_")[0] for p in (academy_root / "capstones").glob("CAP-*.md")
    )

    # Full-package SHA-256 checksums covering EVERY file in academy/ except manifest.json
    checksums: dict[str, str] = {}
    for p in sorted(academy_root.rglob("*")):
        if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts and p.suffix != ".pyc":
            rel = p.relative_to(academy_root).as_posix()
            checksums[rel] = _sha256_file(p)

    manifest_schema = json.loads((academy_root / "schemas" / "manifest.schema.json").read_text(encoding="utf-8"))
    manifest_validator = Draft202012Validator(manifest_schema)

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "authoritative_catalog_topics": 400,
        "prioritization_targets": {
            "total_topics": 400,
            "deep_dive_topics": 280,
            "worked_derivation_topics": 80,
            "target_questions_minimum": 1280,
            "target_laboratories": 40,
            "target_capstones": 12,
        },
        "completed_deliverables": {
            "completed_lesson_count": len(completed_lesson_ids),
            "completed_topic_ids": completed_lesson_ids,
            "completed_question_count": r2["completed_questions_count"],
            "completed_solution_count": r2["completed_solutions_count"],
            "completed_laboratory_count": len(completed_lab_ids),
            "completed_laboratory_ids": completed_lab_ids,
            "completed_capstone_count": len(completed_capstone_ids),
            "completed_capstone_ids": completed_capstone_ids,
            "math_verification_scripts_passed": r3["math_verification_scripts_passed"],
        },
        "validation_status": {
            "all_validators_passed": False,
            "catalog_and_graph": r1,
            "lessons_and_assessments": r2,
            "math_and_labs": r3,
            "checksum_verification": {},
            "manifest_schema_valid": False,
        },
        "remaining_work": {
            "remaining_lessons": 400 - len(completed_lesson_ids),
            "remaining_questions_to_1280": max(0, 1280 - r2["completed_questions_count"]),
            "remaining_laboratories": max(0, 40 - len(completed_lab_ids)),
            "remaining_capstones": max(0, 12 - len(completed_capstone_ids)),
        },
        "known_limitations": [
            "Rubric-based human-review assessment items require human/mentor grading beyond schema and anti-boilerplate checks.",
            "Proposed curriculum prerequisite edges (380) in proposed_curriculum_edges.csv remain explicitly unverified (requires_human_review=true) and separate from the 60 authoritative seed edges.",
        ],
        "file_checksums_sha256": checksums,
    }

    chk = verify_all_checksums(academy_root, manifest)
    manifest["validation_status"]["checksum_verification"] = chk
    m_errs = list(manifest_validator.iter_errors(manifest))
    manifest["validation_status"]["manifest_schema_valid"] = len(m_errs) == 0
    if m_errs:
        manifest["validation_status"]["manifest_schema_errors"] = [e.message for e in m_errs[:5]]

    all_passed = bool(r1["passed"] and r2["passed"] and r3["passed"] and chk["passed"] and len(m_errs) == 0)
    manifest["validation_status"]["all_validators_passed"] = all_passed

    (academy_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    auth = root.parent / "data" / "curriculum_400.csv"
    m = run_all(root, authoritative_csv=auth if auth.exists() else None)
    chk_n = m["validation_status"]["checksum_verification"]["total_release_files_hashed_and_verified"]
    print(
        f"ALL VALIDATORS PASSED: {m['validation_status']['all_validators_passed']} | "
        f"Lessons={m['completed_deliverables']['completed_lesson_count']}/400 | "
        f"Questions={m['completed_deliverables']['completed_question_count']}/1280 | "
        f"Labs={m['completed_deliverables']['completed_laboratory_count']}/40 | "
        f"Capstones={m['completed_deliverables']['completed_capstone_count']}/12 | "
        f"SHA256 Verified={chk_n} files"
    )
    raise SystemExit(0 if m["validation_status"]["all_validators_passed"] else 1)
