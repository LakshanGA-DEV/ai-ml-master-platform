"""Structured Academy importer, server-side quiz grading, offline lab ZIPs, and capstone workspaces."""

from __future__ import annotations

import io
import csv
import hashlib
import json
import math
import re
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .store import DEFAULT_PACKAGE, digest, field, insert, log, now, record, require, rows, uid

CORRELATED_RETRY_COOLDOWN_HOURS = 24
DEFAULT_QUIZ_PASS_THRESHOLD = 70.0




def verify_academy_integrity(academy_dir: Path) -> dict[str, Any]:
    """Check the exact published file set before reading any Academy input.

    The existing Academy manifest contains every release file (excluding itself).
    Python bytecode caches, which are created by local validation, are not release
    inputs and are deliberately ignored. No symlink or path traversal is accepted.
    """
    base = academy_dir.resolve(strict=True)
    manifest_file = base / "manifest.json"
    require(manifest_file.is_file() and not manifest_file.is_symlink(), "Academy manifest missing")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    checksums = manifest.get("file_checksums_sha256")
    require(isinstance(checksums, dict) and checksums, "Academy checksum manifest missing")

    expected = set()
    for name, expected_hash in checksums.items():
        require(isinstance(name, str) and isinstance(expected_hash, str), "Malformed Academy checksum record")
        rel = Path(name)
        require(not rel.is_absolute() and ".." not in rel.parts and name != "manifest.json", "Unsafe Academy path")
        require(re.fullmatch(r"[0-9a-f]{64}", expected_hash) is not None, "Invalid Academy hash format")
        file = base / rel
        require(file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(base), f"Missing or unsafe Academy file: {name}")
        require(hashlib.sha256(file.read_bytes()).hexdigest() == expected_hash, f"Academy checksum mismatch: {name}")
        expected.add(rel.as_posix())

    observed = set()
    for item in base.rglob("*"):
        rel = item.relative_to(base)
        if "__pycache__" in rel.parts or rel.suffix in (".pyc", ".pyo") or item.name == ".DS_Store":
            continue
        require(not item.is_symlink(), f"Unexpected symlink in Academy: {rel}")
        if item.is_file() and rel.as_posix() != "manifest.json":
            observed.add(rel.as_posix())
    require(observed == expected,
            f"Academy file list mismatch: missing={sorted(expected - observed)[:5]}, extra={sorted(observed - expected)[:5]}")
    return manifest


def safe_academy_file(academy_dir: Path, relative: str) -> Path:
    """A content-index path must remain a published file inside its Academy."""
    require(isinstance(relative, str) and relative, "Missing Academy relative path")
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe Academy file reference")
    target = academy_dir / rel
    require(target.is_file() and not target.is_symlink() and target.resolve().is_relative_to(academy_dir.resolve()),
            "Invalid Academy file reference")
    return target

def _extract_capstone_milestones(body_md: str) -> list[str]:
    """Extract numbered milestone lines from Section 8 of a capstone Markdown spec."""
    milestones: list[str] = []
    in_sec8 = False
    for line in body_md.splitlines():
        s = line.strip()
        if s.startswith("## 8."):
            in_sec8 = True
            continue
        if in_sec8 and s.startswith("## "):
            break
        if in_sec8 and re.match(r"^[0-9]+\.\s+", s):
            milestones.append(re.sub(r"^[0-9]+\.\s+", "", s))
    return milestones


def _extract_lab_topics(readme_md: str, valid_topics: set[str]) -> list[str]:
    found = re.findall(r"\b[MDXEA][0-9]{3}\b", readme_md)
    ordered: list[str] = []
    for t in found:
        if t in valid_topics and t not in ordered:
            ordered.append(t)
    return ordered


def _extract_lab_title(readme_md: str, fallback: str) -> str:
    for line in readme_md.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _validate_catalog(c, academy_dir):
    catalog = list(csv.DictReader((academy_dir / "catalog/topics_400.csv").read_text(encoding="utf-8").splitlines()))
    expected = {(r[0], r[1], r[2], r[3]) for r in c.execute("SELECT id,title,track,position FROM topic")}
    observed = {(r["topic_id"], r["topic_name"], r["track"], int(r["relative_order"])) for r in catalog}
    require(len(catalog) == len(expected) and observed == expected,
            "Academy catalog does not match the application curriculum")


def _validate_question_pair(q, sol):
    """Validate the grading contract with trusted application rules, not uploaded schemas."""
    qid = q["question_id"]
    tid = q["topic_id"]
    require(re.fullmatch(r"Q-" + re.escape(tid) + r"-[0-9]{2}", qid), "Question ID/topic mismatch: " + qid)
    require(sol["topic_id"] == tid and sol["grading_mode"] == q["grading_mode"], "Question/solution metadata mismatch: " + qid)
    allowed = {"schema_version", "question_id", "topic_id", "difficulty", "modality", "grading_mode", "problem_statement", "choices", "code_context", "estimated_required_knowledge"}
    require(set(q) <= allowed, "Unexpected student question fields: " + qid)
    if q["grading_mode"] == "objective_auto":
        answer = sol["correct_answer"]
        choices = q.get("choices")
        if q["modality"] == "numerical":
            require(not choices and type(answer) in (int, float) and math.isfinite(answer), "Invalid numeric answer: " + qid)
            tol = sol.get("numeric_tolerance")
            require(tol is None or (type(tol) in (int,float) and math.isfinite(tol) and tol >= 0), "Invalid numeric tolerance: " + qid)
        elif choices:
            require(isinstance(choices, list) and len(choices) >= 2 and all(isinstance(x, str) and re.match(r"^[A-Z][.)]\s", x) for x in choices), "Invalid choice format: " + qid)
            labels = [x[0] for x in choices]
            require(len(labels) == len(set(labels)) and answer in labels, "Invalid choice answer: " + qid)
        else:
            require(isinstance(answer, str) and bool(answer.strip()) and q["modality"] != "conceptual_mcq", "Invalid objective answer: " + qid)


def _structured_ids(c, package, version):
    if version is None:
        return set()
    found = set()
    for table, column, predicate in (("resource", "id", " AND kind='lesson'"),
                                      ("academy_question", "question_id", ""),
                                      ("academy_lab", "lab_id", ""),
                                      ("academy_capstone", "capstone_id", "")):
        found.update((table, r[0]) for r in c.execute(
            f"SELECT {column} FROM {table} WHERE package=? AND version=?" + predicate, (package, version)))
    return found


def import_academy_directory(
    c,
    academy_dir: Path,
    package: str = DEFAULT_PACKAGE,
    version: int = 1,
) -> dict[str, Any]:
    """Transactionally and idempotently import a validated Academy directory into SQLite.

    - Preserves all existing personal learning history and project records.
    - Enforces immutable (package, version) semantics: identical replay succeeds without duplicates;
      conflicting content on an existing version rejects atomically.
    - Keeps student-facing questions strictly separated from academy_answer_key.
    """
    require(re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,79}", package or ""), "Invalid package identifier")
    require(type(version) is int and version > 0, "Invalid content version")
    require(academy_dir.is_dir() and (academy_dir / "manifest.json").is_file(), "Invalid academy directory")

    published_manifest = verify_academy_integrity(academy_dir)
    _validate_catalog(c, academy_dir)
    valid_topics = {r[0] for r in c.execute("SELECT id FROM topic")}

    # Collect lessons
    lessons: list[dict[str, Any]] = []
    for lf in sorted((academy_dir / "lessons" / "json").glob("*.json")):
        lessons.extend(json.loads(lf.read_text(encoding="utf-8")))

    # Collect questions & separated solutions
    questions: list[dict[str, Any]] = []
    for qf in sorted((academy_dir / "assessments").glob("*_questions.json")):
        questions.extend(json.loads(qf.read_text(encoding="utf-8")))

    solutions_by_qid: dict[str, dict[str, Any]] = {}
    for sf in sorted((academy_dir / "solutions").glob("*_solutions.json")):
        for s in json.loads(sf.read_text(encoding="utf-8")):
            require(s["question_id"] not in solutions_by_qid, "Duplicate solution ID: " + s["question_id"])
            solutions_by_qid[s["question_id"]] = s

    require(len(questions) == len({q["question_id"] for q in questions}), "Duplicate question ID")
    require(
        set(q["question_id"] for q in questions) == set(solutions_by_qid.keys()),
        "Question and solution IDs do not match 1-to-1",
    )

    for q in questions:
        _validate_question_pair(q, solutions_by_qid[q["question_id"]])

    # Collect laboratories (excluding reference_solution.py from student-facing table)
    labs: list[dict[str, Any]] = []
    for ldir in sorted(p for p in (academy_dir / "laboratories").glob("LAB-*") if p.is_dir()):
        lab_id = ldir.name.split("_")[0]
        slug = ldir.name[len(lab_id) + 1 :] if "_" in ldir.name else ldir.name
        readme = (ldir / "README.md").read_text(encoding="utf-8")
        labs.append(
            {
                "lab_id": lab_id,
                "slug": slug,
                "title": _extract_lab_title(readme, ldir.name),
                "topic_ids": _extract_lab_topics(readme, valid_topics),
                "compute_tier": "cpu_core_optional_gpu" if "cpu_core_optional_gpu" in readme else "cpu_only",
                "estimated_minutes": 35,
                "readme_md": readme,
                "starter_py": (ldir / "starter.py").read_text(encoding="utf-8"),
                "data_generator_py": (ldir / "data_generator.py").read_text(encoding="utf-8"),
                "test_lab_py": (ldir / "test_lab.py").read_text(encoding="utf-8"),
            }
        )

    # Collect capstones
    capstones: list[dict[str, Any]] = []
    cap_idx_path = academy_dir / "capstones" / "capstones_index.json"
    if cap_idx_path.exists():
        for rec in json.loads(cap_idx_path.read_text(encoding="utf-8")):
            body_md = safe_academy_file(academy_dir, rec["markdown_path"]).read_text(encoding="utf-8")
            capstones.append(
                {
                    "capstone_id": rec["capstone_id"],
                    "slug": rec["slug"],
                    "title": rec["title"],
                    "difficulty": rec["difficulty"],
                    "topic_ids": [t for t in rec["topic_ids"] if t in valid_topics],
                    "compute_tier": rec["compute_tier"],
                    "body_md": body_md,
                    "milestones": _extract_capstone_milestones(body_md),
                }
            )

    counts = published_manifest["completed_deliverables"]
    for name, records, key, count_key in (
        ("lessons", lessons, "topic_id", "completed_lesson_count"),
        ("questions", questions, "question_id", "completed_question_count"),
        ("labs", labs, "lab_id", "completed_laboratory_count"),
        ("capstones", capstones, "capstone_id", "completed_capstone_count"),
    ):
        require(len(records) == len({r[key] for r in records}), "Duplicate Academy " + name + " ID")
        require(type(counts[count_key]) is int and counts[count_key] == len(records), "Academy manifest inventory mismatch: " + name)
    require(bool(lessons), "Academy contains no lessons")
    new_ids = ({("resource", "lesson-" + r["topic_id"]) for r in lessons}
               | {("academy_question", r["question_id"]) for r in questions}
               | {("academy_lab", r["lab_id"]) for r in labs}
               | {("academy_capstone", r["capstone_id"]) for r in capstones})

    bundle_sig = digest(
        {
            "package": package,
            "version": version,
            "lessons": [l["topic_id"] for l in lessons],
            "questions": [q["question_id"] for q in questions],
            "labs": [l["lab_id"] for l in labs],
            "capstones": [cp["capstone_id"] for cp in capstones],
            "manifest_checksums": published_manifest["file_checksums_sha256"],
        }
    )

    existing_row = c.execute(
        "SELECT digest FROM academy WHERE package=? AND version=?", (package, version)
    ).fetchone()
    if existing_row:
        require(existing_row[0] == bundle_sig, "Published version conflicts with existing content")
        return {
            "package": package,
            "version": version,
            "status": "already_imported",
            "lessons": len(lessons),
            "questions": len(questions),
            "labs": len(labs),
            "capstones": len(capstones),
        }

    max_ver = c.execute("SELECT max(version) FROM academy WHERE package=?", (package,)).fetchone()[0]
    require(max_ver is None or version > max_ver, "Version must advance")
    # Legacy read-only imports can use different resource IDs; do not demand legacy ID parity.
    old_ids = _structured_ids(c, package, max_ver)
    if any(table != "resource" for table, _ in old_ids):
        require(not (old_ids - new_ids), "Cumulative update would remove existing Academy resources")

    c.execute("INSERT INTO academy VALUES(?,?,?)", (package, version, bundle_sig))

    # Lessons go in the shared resource table that topic pages read
    for l in lessons:
        tid = l["topic_id"]
        require(tid in valid_topics, f"Unknown topic_id in lesson: {tid}")
        md_candidates = list((academy_dir / "lessons" / "markdown").glob(f"*/{tid}.md"))
        body = md_candidates[0].read_text(encoding="utf-8") if md_candidates else l["definition"]
        c.execute(
            "INSERT INTO resource VALUES(?,?,?,?,?,?,?)",
            (package, version, f"lesson-{tid}", tid, "lesson", f"{tid} — {l['topic_name']}", body),
        )

    # Populate structured student questions & separated server-side answer keys
    for q in questions:
        tid = q["topic_id"]
        require(tid in valid_topics, f"Unknown topic_id in question: {tid}")
        qid = q["question_id"]
        sol = solutions_by_qid[qid]
        c.execute(
            "INSERT INTO academy_question VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                package,
                version,
                qid,
                tid,
                q["difficulty"],
                q["modality"],
                q["grading_mode"],
                q["problem_statement"],
                json.dumps(q.get("choices")) if q.get("choices") is not None else None,
                q.get("code_context"),
                json.dumps(q.get("estimated_required_knowledge", [])),
            ),
        )
        c.execute(
            "INSERT INTO academy_answer_key VALUES(?,?,?,?,?,?,?,?)",
            (
                package,
                version,
                qid,
                json.dumps(sol["correct_answer"]),
                sol.get("numeric_tolerance"),
                json.dumps(sol.get("evaluation_criteria")) if sol.get("evaluation_criteria") is not None else None,
                sol["step_by_step_solution"],
                json.dumps(sol.get("common_mistakes", [])),
            ),
        )

    # Populate structured labs & cross-listed topic references
    for lb in labs:
        c.execute(
            "INSERT INTO academy_lab VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                package,
                version,
                lb["lab_id"],
                lb["slug"],
                lb["title"],
                json.dumps(lb["topic_ids"]),
                lb["compute_tier"],
                lb["estimated_minutes"],
                lb["readme_md"],
                lb["starter_py"],
                lb["data_generator_py"],
                lb["test_lab_py"],
            ),
        )
        for tid in lb["topic_ids"]:
            c.execute(
                "INSERT INTO resource VALUES(?,?,?,?,?,?,?)",
                (package, version, f"lab-{lb['lab_id']}-{tid}", tid, "coding-lab", lb["title"], lb["readme_md"]),
            )

    # Populate structured capstones & cross-listed topic references
    for cp in capstones:
        c.execute(
            "INSERT INTO academy_capstone VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                package,
                version,
                cp["capstone_id"],
                cp["slug"],
                cp["title"],
                cp["difficulty"],
                json.dumps(cp["topic_ids"]),
                cp["compute_tier"],
                cp["body_md"],
                json.dumps(cp["milestones"]),
            ),
        )
        for tid in cp["topic_ids"]:
            c.execute(
                "INSERT INTO resource VALUES(?,?,?,?,?,?,?)",
                (package, version, f"capstone-{cp['capstone_id']}-{tid}", tid, "capstone", cp["title"], cp["body_md"]),
            )

    return {
        "package": package,
        "version": version,
        "status": "imported",
        "lessons": len(lessons),
        "questions": len(questions),
        "labs": len(labs),
        "capstones": len(capstones),
    }


def get_topic_quiz(c, topic: str) -> dict[str, Any]:
    """Return ONLY student-facing questions for the latest imported package version.

    NEVER queries or exposes academy_answer_key.
    """
    q_rows = rows(
        c,
        """
        SELECT q.package, q.version, q.question_id, q.topic, q.difficulty, q.modality,
               q.grading_mode, q.prompt, q.choices_json, q.code_context, q.estimated_prereqs_json
        FROM academy_question q
        JOIN (SELECT package, max(version) AS version FROM academy GROUP BY package) latest
          USING(package, version)
        WHERE q.topic=?
        ORDER BY q.package, q.question_id
        """,
        (topic,),
    )
    formatted = [
        {
            "package": r["package"],
            "version": r["version"],
            "question_id": r["question_id"],
            "topic": r["topic"],
            "difficulty": r["difficulty"],
            "modality": r["modality"],
            "grading_mode": r["grading_mode"],
            "prompt": r["prompt"],
            "choices": json.loads(r["choices_json"]) if r["choices_json"] else None,
            "code_context": r["code_context"],
            "estimated_required_knowledge": json.loads(r["estimated_prereqs_json"]),
        }
        for r in q_rows
    ]
    history = rows(
        c,
        "SELECT session_id, activity_id, package, version, submitted_at, auto_score, auto_possible, human_review_count, is_correlated_retry FROM quiz_session WHERE topic=? ORDER BY submitted_at DESC",
        (topic,),
    )
    return {"topic": topic, "questions": formatted, "history": history}


def _grade_objective(modality: str, submitted: Any, correct: Any, tolerance: float | None, choices=None) -> bool:
    if modality == "numerical":
        if isinstance(submitted, bool):
            return False
        try:
            sub_f = float(submitted)
            cor_f = float(correct)
        except (TypeError, ValueError, OverflowError):
            return False
        if not (math.isfinite(sub_f) and math.isfinite(cor_f)):
            return False
        tol = float(tolerance) if tolerance is not None else 1e-4
        return abs(sub_f - cor_f) <= tol
    if not isinstance(submitted, str):
        return False
    sub_s = submitted.strip().casefold()
    cor_s = str(correct).strip().casefold()
    if choices:
        return sub_s == cor_s or any(x[0].casefold() == cor_s and x.strip().casefold() == sub_s for x in choices)
    return sub_s == cor_s


def submit_topic_quiz(c, d: dict[str, Any]) -> dict[str, Any]:
    """Grade a multi-question quiz as ONE assessment occasion and store per-question responses.

    - Prevents correlated/repeated retakes within 24h from inflating mastery confidence
      (sets eligible=0, is_correlated_retry=1 while still recording transparent history).
    - Reveals permitted step-by-step solutions and rubrics ONLY after submission.
    """
    topic = field(d, "topic")
    package = field(d, "package")
    version = d.get("version")
    require(type(version) is int and version > 0, "Invalid version")
    answers = d.get("answers")
    require(isinstance(answers, dict) and len(answers) > 0, "Submit at least one answer")

    q_rows = rows(
        c,
        """
        SELECT q.question_id, q.modality, q.grading_mode, q.difficulty, q.choices_json,
               k.correct_answer_json, k.numeric_tolerance, k.evaluation_criteria_json,
               k.step_by_step_solution, k.common_mistakes_json
        FROM academy_question q
        JOIN academy_answer_key k USING(package, version, question_id)
        WHERE q.package=? AND q.version=? AND q.topic=?
        ORDER BY q.question_id
        """,
        (package, version, topic),
    )
    require(len(q_rows) > 0, "No quiz questions found for this topic and content version")
    q_map = {r["question_id"]: r for r in q_rows}
    for qid in answers:
        require(qid in q_map, f"Unknown question_id for this quiz: {qid}")

    auto_score = 0.0
    auto_possible = 0.0
    human_review_count = 0
    mistakes_summary: list[str] = []
    feedback: list[dict[str, Any]] = []
    response_rows: list[tuple[Any, ...]] = []

    for qid in sorted(answers.keys()):
        q = q_map[qid]
        sub_val = answers[qid]
        correct_val = json.loads(q["correct_answer_json"])
        eval_crit = json.loads(q["evaluation_criteria_json"]) if q["evaluation_criteria_json"] else None
        common_mistakes = json.loads(q["common_mistakes_json"])

        if q["grading_mode"] == "objective_auto":
            auto_possible += 1.0
            ok = _grade_objective(q["modality"], sub_val, correct_val, q["numeric_tolerance"], json.loads(q["choices_json"]) if q["choices_json"] else None)
            if ok:
                auto_score += 1.0
            else:
                mistakes_summary.append(f"{qid}: {common_mistakes[0] if common_mistakes else 'incorrect'}")
            is_correct_db: int | None = int(ok)
        else:
            human_review_count += 1
            is_correct_db = None

        response_rows.append((package, version, qid, json.dumps(sub_val), is_correct_db, q["grading_mode"]))
        feedback.append(
            {
                "question_id": qid,
                "grading_mode": q["grading_mode"],
                "submitted_answer": sub_val,
                "is_correct": None if is_correct_db is None else bool(is_correct_db),
                "correct_answer": correct_val,
                "evaluation_criteria": eval_crit,
                "step_by_step_solution": q["step_by_step_solution"],
                "common_mistakes": common_mistakes,
            }
        )

    # Anti-inflation check: correlated retake within 24 hours on the same (package, topic) across versions
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=CORRELATED_RETRY_COOLDOWN_HOURS)).isoformat()
    recent = c.execute(
        """
        SELECT 1 FROM quiz_session
        WHERE package=? AND topic=? AND is_correlated_retry=0 AND submitted_at >= ?
        LIMIT 1
        """,
        (package, topic, cutoff),
    ).fetchone()
    is_correlated = 1 if recent else 0

    # Eligible for Beta-Binomial mastery update ONLY if objective items exist AND not a correlated retry
    eligible = 1 if (auto_possible > 0 and not is_correlated) else 0
    ts_now = now()

    active_sess = c.execute(
        "SELECT id FROM activity WHERE topic=? AND kind='session' AND ended IS NULL", (topic,)
    ).fetchone()

    # Record ONE activity(kind='attempt') occasion for the entire multi-question quiz
    rubric_label = f"academy:{package}:v{version}"
    activity_id = record(
        c,
        topic,
        "attempt",
        session_id=active_sess[0] if active_sess else None,
        score=auto_score,
        possible=auto_possible if auto_possible > 0 else float(len(answers)),
        threshold=DEFAULT_QUIZ_PASS_THRESHOLD,
        rubric=rubric_label,
        eligible=eligible,
        mistake="; ".join(mistakes_summary)[:500],
        correction="Reviewed post-submission solutions" if mistakes_summary else "",
    )

    session_id = uid()
    insert(
        c,
        "quiz_session",
        {
            "session_id": session_id,
            "activity_id": activity_id,
            "package": package,
            "version": version,
            "topic": topic,
            "submitted_at": ts_now,
            "auto_score": auto_score,
            "auto_possible": auto_possible,
            "human_review_count": human_review_count,
            "is_correlated_retry": is_correlated,
        },
    )
    for pkg, ver, qid, sub_j, corr_db, gmode in response_rows:
        c.execute(
            "INSERT INTO quiz_response VALUES(?,?,?,?,?,?,?)",
            (session_id, pkg, ver, qid, sub_j, corr_db, gmode),
        )

    if eligible:
        passed = 100.0 * auto_score >= DEFAULT_QUIZ_PASS_THRESHOLD * auto_possible
        record(
            c,
            topic,
            "revision",
            due=(date.today() + timedelta(days=7 if passed else 1)).isoformat(),
            body=f"Academy quiz {session_id} ({int(auto_score)}/{int(auto_possible)})",
        )

    return {
        "session_id": session_id,
        "activity_id": activity_id,
        "package": package,
        "version": version,
        "topic": topic,
        "auto_score": auto_score,
        "auto_possible": auto_possible,
        "human_review_count": human_review_count,
        "eligible_for_mastery": bool(eligible),
        "is_correlated_retry": bool(is_correlated),
        "anti_inflation_note": (
            "Correlated retake within 24h recorded for practice only (excluded from mastery confidence update)."
            if is_correlated
            else (
                "Human-review-only submission recorded; mastery awaits objective grading."
                if auto_possible == 0
                else "Recorded as ONE mastery assessment occasion."
            )
        ),
        "feedback": feedback,
    }


def list_labs(c) -> list[dict[str, Any]]:
    """List latest imported coding laboratories with per-(package, version, lab_id) student progress."""
    lab_rows = rows(
        c,
        """
        SELECT l.package, l.version, l.lab_id, l.slug, l.title, l.topic_ids_json,
               l.compute_tier, l.estimated_minutes, l.readme_md, l.starter_py,
               COALESCE(p.status, 'not-started') AS status,
               p.updated_at AS progress_updated_at,
               COALESCE(p.notes, '') AS progress_notes
        FROM academy_lab l
        JOIN (SELECT package, max(version) AS version FROM academy GROUP BY package) latest
          USING(package, version)
        LEFT JOIN lab_progress p USING(package, version, lab_id)
        ORDER BY l.lab_id
        """,
    )
    return [
        {
            "package": r["package"],
            "version": r["version"],
            "lab_id": r["lab_id"],
            "slug": r["slug"],
            "title": r["title"],
            "topic_ids": json.loads(r["topic_ids_json"]),
            "compute_tier": r["compute_tier"],
            "estimated_minutes": r["estimated_minutes"],
            "readme_md": r["readme_md"],
            "starter_py": r["starter_py"],
            "status": r["status"],
            "progress_updated_at": r["progress_updated_at"],
            "progress_notes": r["progress_notes"],
        }
        for r in lab_rows
    ]


def build_lab_download_zip(c, package: str, version: int, lab_id: str) -> tuple[str, bytes]:
    """Build a safe offline student ZIP for a coding lab (no reference_solution, no in-process execution)."""
    row = c.execute(
        "SELECT slug, readme_md, starter_py, data_generator_py, test_lab_py FROM academy_lab WHERE package=? AND version=? AND lab_id=?",
        (package, version, lab_id),
    ).fetchone()
    require(row is not None, "Unknown laboratory")
    buf = io.BytesIO()
    prefix = f"{lab_id}_{row['slug']}"
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}/README.md", row["readme_md"])
        zf.writestr(f"{prefix}/starter.py", row["starter_py"])
        zf.writestr(f"{prefix}/data_generator.py", row["data_generator_py"])
        zf.writestr(f"{prefix}/test_lab.py", row["test_lab_py"])
    return f"{prefix}_v{version}.zip", buf.getvalue()


def update_lab_progress(c, d: dict[str, Any]) -> dict[str, Any]:
    """Update student progress tracked strictly by composite key (package, version, lab_id)."""
    package = field(d, "package")
    version = d.get("version")
    require(type(version) is int and version > 0, "Invalid version")
    lab_id = field(d, "lab_id")
    status = field(d, "status")
    require(status in ("not-started", "downloaded", "tests-passed", "completed"), "Invalid lab status")
    notes = field(d, "notes", False)
    ts = now()
    c.execute(
        """
        INSERT INTO lab_progress(package, version, lab_id, status, updated_at, notes)
        VALUES(?,?,?,?,?,?)
        ON CONFLICT(package, version, lab_id) DO UPDATE SET
          status=excluded.status, updated_at=excluded.updated_at, notes=excluded.notes
        """,
        (package, version, lab_id, status, ts, notes),
    )
    return {"package": package, "version": version, "lab_id": lab_id, "status": status, "updated_at": ts}


def list_capstones(c) -> list[dict[str, Any]]:
    """List latest imported capstone specifications alongside any linked user projects."""
    cap_rows = rows(
        c,
        """
        SELECT cp.package, cp.version, cp.capstone_id, cp.slug, cp.title, cp.difficulty,
               cp.topic_ids_json, cp.compute_tier, cp.body_md, cp.milestones_json
        FROM academy_capstone cp
        JOIN (SELECT package, max(version) AS version FROM academy GROUP BY package) latest
          USING(package, version)
        ORDER BY cp.capstone_id
        """,
    )
    links = rows(c, "SELECT project, package, version, capstone_id FROM project_capstone")
    link_map: dict[tuple[str, int, str], list[str]] = {}
    for lk in links:
        link_map.setdefault((lk["package"], lk["version"], lk["capstone_id"]), []).append(lk["project"])

    return [
        {
            "package": r["package"],
            "version": r["version"],
            "capstone_id": r["capstone_id"],
            "slug": r["slug"],
            "title": r["title"],
            "difficulty": r["difficulty"],
            "topic_ids": json.loads(r["topic_ids_json"]),
            "compute_tier": r["compute_tier"],
            "body_md": r["body_md"],
            "milestones": json.loads(r["milestones_json"]),
            "linked_projects": link_map.get((r["package"], r["version"], r["capstone_id"]), []),
        }
        for r in cap_rows
    ]


def create_project_from_capstone(c, d: dict[str, Any]) -> dict[str, Any]:
    """Create an independent project workspace from an Academy capstone.

    NEVER modifies activity, learning status, or topic mastery.
    """
    package = field(d, "package")
    version = d.get("version")
    require(type(version) is int and version > 0, "Invalid version")
    capstone_id = field(d, "capstone_id")
    cap = c.execute(
        "SELECT title, difficulty, topic_ids_json, compute_tier, milestones_json FROM academy_capstone WHERE package=? AND version=? AND capstone_id=?",
        (package, version, capstone_id),
    ).fetchone()
    require(cap is not None, "Unknown capstone specification")

    proj_id = uid()
    custom_title = field(d, "title", False) or f"{capstone_id}: {cap['title']}"
    insert(
        c,
        "project",
        {
            "id": proj_id,
            "title": custom_title,
            "objectives": f"Complete {capstone_id} ({cap['difficulty']}, {cap['compute_tier']}) independently.",
            "description": f"Workspace initialized from Academy capstone {capstone_id} ({package} v{version}).",
            "stack": "Python 3.11+, NumPy, Pandas, SciPy, Matplotlib, unittest",
            "status": "active",
            "deadline": None,
            "version": 1,
        },
    )
    c.execute(
        "INSERT INTO project_capstone VALUES(?,?,?,?)",
        (proj_id, package, version, capstone_id),
    )
    milestone_ids: list[str] = []
    for m_title in json.loads(cap["milestones_json"]):
        m_id = uid()
        insert(c, "milestone", {"id": m_id, "project": proj_id, "title": m_title[:200], "deadline": None, "done": 0})
        milestone_ids.append(m_id)

    topic_ids = json.loads(cap["topic_ids_json"])
    for tid in topic_ids:
        c.execute("INSERT OR IGNORE INTO project_topic VALUES(?,?)", (proj_id, tid))

    log(c, proj_id, "change", f"Initialized workspace from Academy capstone {capstone_id} ({package} v{version})")
    return {
        "project_id": proj_id,
        "capstone_id": capstone_id,
        "milestones_created": len(milestone_ids),
        "linked_topics": topic_ids,
    }
