"""Validator 2: Full Draft202012 JSON Schema validation, assessment separation, and anti-boilerplate checks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


def _load_validator(schema_path: Path) -> Draft202012Validator:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_lessons_and_assessments(academy_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    with (academy_root / "catalog" / "topics_400.csv").open(newline="", encoding="utf-8") as f:
        valid_topics = {r["topic_id"]: r for r in csv.DictReader(f)}

    lesson_val = _load_validator(academy_root / "schemas" / "lesson.schema.json")
    question_val = _load_validator(academy_root / "schemas" / "question.schema.json")
    solution_val = _load_validator(academy_root / "schemas" / "solution.schema.json")

    schema_checks_passed = 0

    # 1. Validate lessons against lesson.schema.json
    lesson_ids: list[str] = []
    seen_defs: set[str] = set()
    for lf in sorted((academy_root / "lessons" / "json").glob("*.json")):
        items = json.loads(lf.read_text(encoding="utf-8"))
        for item in items:
            tid = item.get("topic_id", "<missing>")
            errs = list(lesson_val.iter_errors(item))
            if errs:
                for e in errs[:3]:
                    errors.append(f"Lesson {tid} schema error ({list(e.path)}): {e.message}")
            else:
                schema_checks_passed += 1

            if tid not in valid_topics:
                errors.append(f"Lesson references invalid topic_id: {tid}")
            defn = str(item.get("definition", "")).strip()
            if defn in seen_defs:
                errors.append(f"Boilerplate duplicate definition detected on {tid}.")
            seen_defs.add(defn)
            if item.get("depth_tier") == "worked_derivation" and not item.get("worked_derivation_example"):
                errors.append(f"Worked-derivation lesson {tid} missing worked_derivation_example.")
            lesson_ids.append(tid)

    if len(lesson_ids) != len(set(lesson_ids)):
        errors.append("Duplicate topic_id found across lesson JSON files.")

    # 2. Validate student-facing questions against question.schema.json (additionalProperties: false enforces separation)
    questions_by_id: dict[str, dict[str, Any]] = {}
    solutions_by_id: dict[str, dict[str, Any]] = {}
    seen_prompts: set[str] = set()

    for qf in sorted((academy_root / "assessments").glob("*_questions.json")):
        for q in json.loads(qf.read_text(encoding="utf-8")):
            qid = q.get("question_id", "<missing>")
            errs = list(question_val.iter_errors(q))
            if errs:
                for e in errs[:3]:
                    errors.append(f"Question {qid} schema error ({list(e.path)}): {e.message}")
            else:
                schema_checks_passed += 1

            tid = q.get("topic_id", "")
            if tid not in valid_topics:
                errors.append(f"Question {qid} references invalid topic_id: {tid}")
            if qid in questions_by_id:
                errors.append(f"Duplicate question_id: {qid}")
            prompt = str(q.get("problem_statement", "")).strip()
            if prompt in seen_prompts:
                errors.append(f"Duplicate/boilerplate problem_statement on {qid}.")
            seen_prompts.add(prompt)
            questions_by_id[qid] = q

    for sf in sorted((academy_root / "solutions").glob("*_solutions.json")):
        for s in json.loads(sf.read_text(encoding="utf-8")):
            qid = s.get("question_id", "<missing>")
            errs = list(solution_val.iter_errors(s))
            if errs:
                for e in errs[:3]:
                    errors.append(f"Solution {qid} schema error ({list(e.path)}): {e.message}")
            else:
                schema_checks_passed += 1

            if qid in solutions_by_id:
                errors.append(f"Duplicate solution question_id: {qid}")
            solutions_by_id[qid] = s

    # Strict 1-to-1 parity between questions and solutions
    q_only = set(questions_by_id) - set(solutions_by_id)
    s_only = set(solutions_by_id) - set(questions_by_id)
    if q_only:
        errors.append(f"Questions missing solutions: {sorted(q_only)[:10]}")
    if s_only:
        errors.append(f"Solutions without matching questions: {sorted(s_only)[:10]}")

    for qid in set(questions_by_id).intersection(solutions_by_id):
        if questions_by_id[qid]["grading_mode"] != solutions_by_id[qid]["grading_mode"]:
            errors.append(f"grading_mode mismatch between question & solution for {qid}")

    return {
        "validator": "validate_lessons_and_assessments",
        "passed": len(errors) == 0,
        "json_schema_validator": "jsonschema.Draft202012Validator",
        "schema_records_validated": schema_checks_passed,
        "completed_lessons_count": len(set(lesson_ids)),
        "completed_questions_count": len(questions_by_id),
        "completed_solutions_count": len(solutions_by_id),
        "objective_auto_questions": sum(1 for q in questions_by_id.values() if q.get("grading_mode") == "objective_auto"),
        "human_review_questions": sum(1 for q in questions_by_id.values() if q.get("grading_mode") == "rubric_human_review"),
        "errors": errors,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = validate_lessons_and_assessments(root)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)
