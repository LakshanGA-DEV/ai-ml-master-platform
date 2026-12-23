"""Validator 3: Math verification scripts, executable lab tests, capstone JSON Schema, and Markdown LaTeX integrity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

CORRUPT_CONTROL_CHARS = ("\x07", "\x08", "\x0b", "\x0c")


def validate_math_and_labs(academy_root: Path) -> dict[str, Any]:
    errors: list[str] = []

    # 1. Execute every embedded math_verification_script in lessons/json/*.json
    math_checks_run = 0
    math_checks_passed = 0
    for lf in sorted((academy_root / "lessons" / "json").glob("*.json")):
        for item in json.loads(lf.read_text(encoding="utf-8")):
            script = item.get("math_verification_script")
            if script:
                math_checks_run += 1
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if proc.returncode == 0:
                    math_checks_passed += 1
                else:
                    errors.append(
                        f"Math verification failed for {item['topic_id']}: {proc.stderr.strip()[:300]}"
                    )

    # 2. Execute every laboratory's test_lab.py against reference_solution.py (must PASS) and starter.py (must FAIL)
    lab_dirs = sorted(p for p in (academy_root / "laboratories").glob("LAB-*") if p.is_dir())
    lab_results: list[dict[str, Any]] = []
    required_lab_files = ["README.md", "data_generator.py", "starter.py", "reference_solution.py", "test_lab.py"]

    for ldir in lab_dirs:
        missing = [fn for fn in required_lab_files if not (ldir / fn).exists()]
        if missing:
            errors.append(f"Lab {ldir.name} missing required files: {missing}")
            continue

        ref_proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_lab.py", "-v"],
            cwd=str(ldir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        ref_ok = ref_proc.returncode == 0
        if not ref_ok:
            errors.append(f"Lab {ldir.name} reference_solution FAILED tests:\n{ref_proc.stderr[-300:]}")

        env = dict(os.environ, LAB_TEST_TARGET="starter")
        st_proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_lab.py"],
            cwd=str(ldir),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        starter_fails_as_expected = st_proc.returncode != 0
        if not starter_fails_as_expected:
            errors.append(f"Lab {ldir.name} starter.py unexpectedly PASSED tests without student work!")

        lab_results.append(
            {
                "lab_dir": ldir.name,
                "reference_solution_passed": ref_ok,
                "starter_fails_as_expected": starter_fails_as_expected,
            }
        )

    # 3. Validate capstones (12 sections + capstone.schema.json)
    cap_schema = json.loads((academy_root / "schemas" / "capstone.schema.json").read_text(encoding="utf-8"))
    cap_val = Draft202012Validator(cap_schema)
    cap_index_path = academy_root / "capstones" / "capstones_index.json"
    cap_schema_checked = 0
    if cap_index_path.exists():
        for rec in json.loads(cap_index_path.read_text(encoding="utf-8")):
            errs = list(cap_val.iter_errors(rec))
            if errs:
                errors.append(f"Capstone {rec.get('capstone_id')} schema error: {errs[0].message}")
            else:
                cap_schema_checked += 1

    cap_files = sorted((academy_root / "capstones").glob("CAP-*.md"))
    capstones_verified = 0
    for cf in cap_files:
        text = cf.read_text(encoding="utf-8")
        if not all(f"## {i}." in text for i in range(1, 13)):
            errors.append(f"Capstone {cf.name} missing one or more required sections (1..12).")
        else:
            capstones_verified += 1

    # 4. Scan ALL Markdown files for corrupted LaTeX control characters (\x0c, \x08, \x07, \x0b)
    md_files_scanned = 0
    for md_p in sorted(academy_root.rglob("*.md")):
        md_files_scanned += 1
        raw = md_p.read_text(encoding="utf-8")
        for ch in CORRUPT_CONTROL_CHARS:
            if ch in raw:
                errors.append(f"Corrupted control char {repr(ch)} found in {md_p.relative_to(academy_root)}")

    return {
        "validator": "validate_math_and_labs",
        "passed": len(errors) == 0,
        "math_verification_scripts_run": math_checks_run,
        "math_verification_scripts_passed": math_checks_passed,
        "labs_verified": len(lab_results),
        "lab_details": lab_results,
        "capstones_verified": capstones_verified,
        "capstone_schema_checked": cap_schema_checked,
        "markdown_files_latex_scanned": md_files_scanned,
        "errors": errors,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = validate_math_and_labs(root)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)
