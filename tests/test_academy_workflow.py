"""Stage 2C comprehensive integration, security, anti-inflation, restart-recovery, and isolation tests."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from contextlib import closing
from pathlib import Path

from adaptive_ml_lab.personal import store
from adaptive_ml_lab.personal.server import make_server
from adaptive_ml_lab.personal.workspace import import_data, snapshot, read_snapshot


class UnifiedPlatformIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.academy_dir = store.ROOT / "academy_content"
        self.assertTrue((self.academy_dir / "manifest.json").is_file(), "Bundled academy_content missing")
        published = json.loads((self.academy_dir / "manifest.json").read_text(encoding="utf-8"))
        completed = published["completed_deliverables"]
        self.expected_content = {
            "lessons": completed["completed_lesson_count"],
            "questions": completed["completed_question_count"],
            "labs": completed["completed_laboratory_count"],
            "capstones": completed["completed_capstone_count"],
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _start_server(self):
        srv = make_server(self.home, port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, t, f"http://127.0.0.1:{srv.server_port}"

    def _stop_server(self, srv, t) -> None:
        srv.shutdown()
        srv.server_close()
        srv.profile_lock.close()
        t.join(timeout=5)

    def _get(self, url: str) -> tuple[int, bytes]:
        with urllib.request.urlopen(url) as resp:
            return resp.status, resp.read()

    def _post(self, base: str, action: str, token: str, payload: dict, key: str | None = None) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Origin": base,
            "X-CSRF-Token": token,
        }
        if key:
            headers["Idempotency-Key"] = key
        req = urllib.request.Request(
            f"{base}/api/{action}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_01_transactional_idempotent_import_and_version_upgrade(self) -> None:
        db = self.home / "workspace.sqlite"
        store.initialize(db)
        with closing(store.connect(db)) as c:
            res1 = store.command(c, "academy-sync", {"package": "mastery.academy", "version": 1}, "sync-v1-key-0001")
            self.assertEqual(res1["status"], "imported")
            self.assertEqual(res1["lessons"], self.expected_content["lessons"])
            self.assertEqual(res1["questions"], self.expected_content["questions"])
            self.assertEqual(res1["labs"], self.expected_content["labs"])
            self.assertEqual(res1["capstones"], self.expected_content["capstones"])

            # Re-importing identical (package, version) with a new idempotency key succeeds without duplicates
            res2 = store.command(c, "academy-sync", {"package": "mastery.academy", "version": 1}, "sync-v1-key-0002")
            self.assertEqual(res2["status"], "already_imported")
            self.assertEqual(c.execute("SELECT count(*) FROM academy_question").fetchone()[0], self.expected_content["questions"])
            self.assertEqual(c.execute("SELECT count(*) FROM academy_answer_key").fetchone()[0], self.expected_content["questions"])
            self.assertEqual(c.execute("SELECT count(*) FROM academy_lab").fetchone()[0], self.expected_content["labs"])
            self.assertEqual(c.execute("SELECT count(*) FROM academy_capstone").fetchone()[0], self.expected_content["capstones"])

            # Advancing to version 2 succeeds cleanly and preserves version 1 rows
            res_v2 = store.command(c, "academy-sync", {"package": "mastery.academy", "version": 2}, "sync-v2-key-0003")
            self.assertEqual(res_v2["status"], "imported")
            self.assertEqual(c.execute("SELECT count(*) FROM academy_question").fetchone()[0], 2 * self.expected_content["questions"])
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_02_answer_keys_never_exposed_on_student_get_apis(self) -> None:
        srv, t, base = self._start_server()
        try:
            _, raw_state = self._get(f"{base}/api/state")
            token = json.loads(raw_state)["token"]
            self._post(base, "academy-sync", token, {"package": "mastery.academy", "version": 1}, key="sync-sec-0001")

            for endpoint in ("/api/state", "/api/materials?topic=X042", "/api/quiz?topic=X042"):
                status, body = self._get(base + endpoint)
                self.assertEqual(status, 200)
                text = body.decode("utf-8")
                for forbidden in ("correct_answer", "step_by_step_solution", "common_mistakes", "evaluation_criteria"):
                    self.assertNotIn(forbidden, text, f"Answer-key field '{forbidden}' leaked on {endpoint}!")

            quiz = json.loads(self._get(f"{base}/api/quiz?topic=X042")[1])
            self.assertEqual(len(quiz["questions"]), 4)
            modes = {q["question_id"]: q["grading_mode"] for q in quiz["questions"]}
            self.assertEqual(modes["Q-X042-01"], "objective_auto")
            self.assertEqual(modes["Q-X042-04"], "rubric_human_review")
        finally:
            self._stop_server(srv, t)

    def test_03_multi_question_quiz_one_occasion_and_anti_inflation_restart_workflow(self) -> None:
        """Full end-to-end learning workflow:
        Open topic -> Read lesson -> Take quiz -> Feedback -> Save -> Restart -> Recover -> Updated recommendation.
        """
        srv, t, base = self._start_server()
        try:
            st = json.loads(self._get(f"{base}/api/state")[1])
            token = st["token"]
            self._post(base, "academy-sync", token, {"package": "mastery.academy", "version": 1}, key="sync-e2e-0001")

            # Read lesson materials for X042
            mats = json.loads(self._get(f"{base}/api/materials?topic=X042")[1])
            self.assertTrue(any(m["kind"] == "lesson" and "Bayes" in m["title"] for m in mats))

            # Submit all 4 questions of X042 (3 objective_auto: 2 right + 1 wrong, 1 rubric_human_review)
            sub1 = self._post(
                base,
                "quiz-submit",
                token,
                {
                    "topic": "X042",
                    "package": "mastery.academy",
                    "version": 1,
                    "answers": {
                        "Q-X042-01": "D",        # correct
                        "Q-X042-02": 0.2687,     # correct within tolerance
                        "Q-X042-03": 0.10,       # wrong (true 0.625)
                        "Q-X042-04": "Adjust log-odds by prior odds ratio assuming invariant P(X|Y).",
                    },
                },
                key="quiz-x042-0001",
            )
            self.assertEqual(sub1["auto_score"], 2.0)
            self.assertEqual(sub1["auto_possible"], 3.0)
            self.assertEqual(sub1["human_review_count"], 1)
            self.assertTrue(sub1["eligible_for_mastery"])
            self.assertFalse(sub1["is_correlated_retry"])
            self.assertEqual(len(sub1["feedback"]), 4)
            # Post-submission explanations ARE revealed
            fb_map = {f["question_id"]: f for f in sub1["feedback"]}
            self.assertTrue(fb_map["Q-X042-01"]["is_correct"])
            self.assertFalse(fb_map["Q-X042-03"]["is_correct"])
            self.assertIsNone(fb_map["Q-X042-04"]["is_correct"])
            self.assertTrue(len(fb_map["Q-X042-03"]["step_by_step_solution"]) > 40)

            # Verify multi-question quiz counted as EXACTLY ONE mastery occasion (n == 1, NOT 4!)
            st_after = json.loads(self._get(f"{base}/api/state")[1])
            self.assertEqual(st_after["progress"]["X042"]["n"], 1)

            # Correlated retake within 24h must NOT inflate mastery confidence (n stays 1!)
            sub2 = self._post(
                base,
                "quiz-submit",
                token,
                {
                    "topic": "X042",
                    "package": "mastery.academy",
                    "version": 1,
                    "answers": {"Q-X042-01": "D", "Q-X042-02": 0.2687, "Q-X042-03": 0.625},
                },
                key="quiz-x042-0002",
            )
            self.assertTrue(sub2["is_correlated_retry"])
            self.assertFalse(sub2["eligible_for_mastery"])
            st_retry = json.loads(self._get(f"{base}/api/state")[1])
            self.assertEqual(st_retry["progress"]["X042"]["n"], 1)
            activity_count_before = len(st_retry["activity"])
        finally:
            self._stop_server(srv, t)

        # Restart fresh Flask server against the same SQLite profile & verify persistence + recommendation
        srv2, t2, base2 = self._start_server()
        try:
            st_reopened = json.loads(self._get(f"{base2}/api/state")[1])
            self.assertEqual(len(st_reopened["activity"]), activity_count_before)
            self.assertEqual(st_reopened["progress"]["X042"]["n"], 1)
            quiz_hist = json.loads(self._get(f"{base2}/api/quiz?topic=X042")[1])["history"]
            self.assertEqual(len(quiz_hist), 2)
            # X042 scored 2/3 (66.7% < 70%) -> must appear in recommendations!
            recs = json.loads(self._get(f"{base2}/api/recommend?budget=60")[1])
            self.assertTrue(any(r["topic"] == "X042" for r in recs))
        finally:
            self._stop_server(srv2, t2)

    def test_04_offline_lab_zip_download_and_composite_fk_progress(self) -> None:
        srv, t, base = self._start_server()
        try:
            token = json.loads(self._get(f"{base}/api/state")[1])["token"]
            self._post(base, "academy-sync", token, {"package": "mastery.academy", "version": 1}, key="sync-lab-0001")

            labs = json.loads(self._get(f"{base}/api/labs")[1])
            self.assertEqual(len(labs), self.expected_content["labs"])

            status, zip_bytes = self._get(f"{base}/api/lab-download?package=mastery.academy&version=1&lab_id=LAB-13")
            self.assertEqual(status, 200)
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                names = zf.namelist()
            self.assertEqual(len(names), 4)
            self.assertTrue(any(n.endswith("starter.py") for n in names))
            self.assertTrue(any(n.endswith("test_lab.py") for n in names))
            # Reference solution must NOT be shipped in student download ZIP
            self.assertFalse(any("reference_solution" in n for n in names))

            # Track lab progress by (package, version, lab_id)
            upd = self._post(
                base,
                "lab-progress",
                token,
                {"package": "mastery.academy", "version": 1, "lab_id": "LAB-13", "status": "tests-passed", "notes": "Passed locally"},
                key="lab-prog-0001",
            )
            self.assertEqual(upd["status"], "tests-passed")
            labs_after = {l["lab_id"]: l for l in json.loads(self._get(f"{base}/api/labs")[1])}
            self.assertEqual(labs_after["LAB-13"]["status"], "tests-passed")
        finally:
            self._stop_server(srv, t)

    def test_05_capstone_to_project_restart_and_mastery_isolation(self) -> None:
        """End-to-end project workflow:
        Create project from capstone -> Complete milestone/task -> Restart -> Recover -> Mastery 100% unchanged.
        """
        srv, t, base = self._start_server()
        try:
            st0 = json.loads(self._get(f"{base}/api/state")[1])
            token = st0["token"]
            self._post(base, "academy-sync", token, {"package": "mastery.academy", "version": 1}, key="sync-cap-0001")
            progress_before = json.loads(self._get(f"{base}/api/state")[1])["progress"]
            activity_before = json.loads(self._get(f"{base}/api/state")[1])["activity"]

            caps = json.loads(self._get(f"{base}/api/capstones")[1])
            self.assertEqual(len(caps), self.expected_content["capstones"])

            created = self._post(
                base,
                "capstone-project",
                token,
                {"package": "mastery.academy", "version": 1, "capstone_id": "CAP-01"},
                key="cap-proj-0001",
            )
            proj_id = created["project_id"]
            self.assertGreaterEqual(created["milestones_created"], 3)

            # Add and complete a task on the capstone project
            task_id = self._post(
                base,
                "task",
                token,
                {"project": proj_id, "title": "Implement point-in-time feature builder"},
                key="cap-task-0001",
            )
            self._post(
                base,
                "task-status",
                token,
                {"project": proj_id, "id": task_id, "done": True},
                key="cap-task-0002",
            )
        finally:
            self._stop_server(srv, t)

        # Reopen fresh server and verify project recovery + strict learning mastery isolation
        srv2, t2, base2 = self._start_server()
        try:
            st_re = json.loads(self._get(f"{base2}/api/state")[1])
            self.assertTrue(any(p["id"] == proj_id for p in st_re["project"]))
            self.assertTrue(any(tk["id"] == task_id and tk["done"] == 1 for tk in st_re["task"]))
            self.assertTrue(any(pc["project"] == proj_id and pc["capstone_id"] == "CAP-01" for pc in st_re["project_capstone"]))
            # Learning progress & activity ledger must be 100% untouched!
            self.assertEqual(st_re["progress"], progress_before)
            self.assertEqual(st_re["activity"], activity_before)
        finally:
            self._stop_server(srv2, t2)

    def test_06_backup_and_restore_preserves_migration_006_tables(self) -> None:
        db = self.home / "workspace.sqlite"
        store.initialize(db)
        with closing(store.connect(db)) as c:
            store.command(c, "academy-sync", {"package": "mastery.academy", "version": 1}, "bk-sync-0001")
            store.command(
                c,
                "quiz-submit",
                {"topic": "X042", "package": "mastery.academy", "version": 1, "answers": {"Q-X042-01": "D"}},
                "bk-quiz-0001",
            )
            store.command(
                c,
                "lab-progress",
                {"package": "mastery.academy", "version": 1, "lab_id": "LAB-01", "status": "completed"},
                "bk-lab-0001",
            )
            store.command(
                c,
                "capstone-project",
                {"package": "mastery.academy", "version": 1, "capstone_id": "CAP-08"},
                "bk-cap-0001",
            )
            snap = snapshot(c, db)
            bundle = read_snapshot(snap)

        db2 = self.home / "restored.sqlite"
        store.initialize(db2)
        with closing(store.connect(db2)) as c2:
            import_data(c2, bundle, replace=True)
            self.assertEqual(c2.execute("SELECT count(*) FROM academy_question").fetchone()[0], self.expected_content["questions"])
            self.assertEqual(c2.execute("SELECT count(*) FROM academy_answer_key").fetchone()[0], self.expected_content["questions"])
            self.assertEqual(c2.execute("SELECT count(*) FROM quiz_session").fetchone()[0], 1)
            self.assertEqual(c2.execute("SELECT count(*) FROM quiz_response").fetchone()[0], 1)
            self.assertEqual(c2.execute("SELECT count(*) FROM lab_progress").fetchone()[0], 1)
            self.assertEqual(c2.execute("SELECT count(*) FROM project_capstone").fetchone()[0], 1)
            self.assertEqual(c2.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main()
