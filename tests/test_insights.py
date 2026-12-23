"""Real-data analytics and safe, portable progress export."""
from __future__ import annotations

import csv
import io
import json
import tempfile
import threading
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from adaptive_ml_lab.personal.insights import _safe_csv_text, progress_csv, study_insights
from adaptive_ml_lab.personal.server import make_server
from adaptive_ml_lab.personal.store import command, connect, initialize, uid
from adaptive_ml_lab.personal.workspace import export


class StudyInsightsUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "workspace.sqlite"
        initialize(self.db)
        self.c = connect(self.db)
        self.addCleanup(self.c.close)
        self.now = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)

    def test_empty_workspace_no_synthetic_mastery_claims(self):
        a = study_insights(self.c, 7, as_of=self.now)
        self.assertEqual(len(a["daily"]), 7)
        self.assertEqual(a["study_minutes"], 0)
        self.assertEqual(a["eligible_assessments"], 0)
        self.assertEqual(a["topics_assessed"], 0)
        self.assertIsNone(a["objective_accuracy"])
        self.assertEqual(sum(x["total"] for x in a["by_track"]), 400)
        self.assertEqual(len(a["by_track"]), 5)

    def test_cross_midnight_duration_and_too_long_sessions(self):
        # One 60-minute session crosses the midnight boundary precisely.
        self.c.execute(
            "INSERT INTO activity(id,topic,kind,at,ended) VALUES(?,?,?,?,?)",
            (uid(), "M001", "session", "2026-11-20T23:30:00+00:00", "2026-11-21T00:30:00+00:00"),
        )
        self.c.execute(
            "INSERT INTO activity(id,topic,kind,at,ended) VALUES(?,?,?,?,?)",
            (uid(), "M002", "session", "2026-11-20T01:00:00+00:00", "2026-11-20T15:00:00+00:00"),
        )
        self.c.commit()
        a = study_insights(self.c, 7, as_of=self.now)
        by_day = {x["day"]: x for x in a["daily"]}
        self.assertEqual(a["study_minutes"], 60)
        self.assertEqual(by_day["2026-11-20"]["study_minutes"], 30)
        self.assertEqual(by_day["2026-11-21"]["study_minutes"], 30)
        self.assertEqual(a["excluded_long_sessions"], 1)
        self.assertEqual(a["closed_sessions"], 1)

    def test_counts_independent_attempts_separately_from_practice(self):
        for eligible in (1, 0, 1):
            self.c.execute(
                "INSERT INTO activity(id,topic,kind,at,score,possible,threshold,rubric,eligible) VALUES(?,?,?,?,?,?,?,?,?)",
                (uid(), "M001", "attempt", "2026-11-21T08:00:00+00:00", 7, 10, 70, "review-v1", eligible),
            )
        self.c.commit()
        a = study_insights(self.c, 7, as_of=self.now)
        self.assertEqual(a["eligible_assessments"], 2)
        self.assertEqual(a["practice_assessments"], 1)
        self.assertEqual(a["topics_assessed"], 1)
        self.assertEqual(a["daily"][-1]["assessments"], 2)

    def test_invalid_period_and_naive_time_rejected(self):
        for period in (0, 8, 31, 500, "30", True):
            with self.assertRaises(ValueError):
                study_insights(self.c, period, as_of=self.now)
        with self.assertRaises(ValueError):
            study_insights(self.c, 7, as_of=datetime(2026, 11, 21))

    def test_csv_preserves_all_topic_rows_and_prevents_formula_execution(self):
        self.c.execute('UPDATE topic SET title=? WHERE id=?', (' =HYPERLINK("http://example.test")', 'M001'))
        self.c.commit()
        bundle_before = export(self.c)
        report = progress_csv(self.c)
        parsed = list(csv.DictReader(io.StringIO(report)))
        self.assertEqual(len(parsed), 400)
        self.assertEqual(len({r["Topic ID"] for r in parsed}), 400)
        row = next(r for r in parsed if r["Topic ID"] == "M001")
        self.assertTrue(row["Topic title"].startswith("'"), row)
        self.assertEqual(row["Eligible assessments"], "0")
        self.assertEqual(row["Estimated pass probability"], "")
        self.assertEqual(export(self.c), bundle_before, "Read-only export must not mutate personal data")

    def test_formula_prefixes_safely_escaped(self):
        for val in ("=SUM(1,2)", "  +HYPERLINK(1)", "@SUM(2)", "-1+2", "\t=1+2"):
            self.assertTrue(_safe_csv_text(val).startswith("'"))
        self.assertEqual(_safe_csv_text("Normal data"), "Normal data")


class StudyInsightsHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.server = make_server(self.home, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.server.profile_lock.close()
        self.thread.join(timeout=5)
        self.tmp.cleanup()

    def test_live_http_json_and_csv_with_correct_headers(self):
        with urlopen(self.base + "/api/insights?days=30") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("no-store", resp.headers["Cache-Control"])
            a = json.load(resp)
            self.assertEqual(a["period_days"], 30)
            self.assertEqual(len(a["daily"]), 30)
        with urlopen(self.base + "/api/progress-csv") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/csv", resp.headers["Content-Type"])
            self.assertIn("attachment; filename", resp.headers["Content-Disposition"])
            report = resp.read().decode("utf-8-sig")
        self.assertEqual(len(list(csv.DictReader(io.StringIO(report)))), 400)
        self.assertNotIn("academy_answer_key", report)
        self.assertNotIn("X-CSRF-Token", report)

    def test_invalid_days_400_and_invalid_host_403(self):
        for suffix in ("?days=1", "?days=x", "?days=999999"):
            with self.assertRaises(HTTPError) as e:
                urlopen(self.base + "/api/insights" + suffix)
            self.assertEqual(e.exception.code, 400)
        req = Request(self.base + "/api/insights", headers={"Host": "example.org"})
        with self.assertRaises(HTTPError) as e:
            urlopen(req)
        self.assertEqual(e.exception.code, 403)

    def test_restart_keeps_real_records_and_insights(self):
        with closing(connect(self.home / "workspace.sqlite")) as c:
            command(c, "status", {"topic": "M001", "status": "completed"}, uid())
        with urlopen(self.base + "/api/insights") as resp:
            first = json.load(resp)
        self.assertEqual(first["topics_completed"], 1)
        # A fresh database connection gives the same figures.
        with closing(connect(self.home / "workspace.sqlite")) as c:
            again = study_insights(c, 30)
        self.assertEqual(first["topics_completed"], again["topics_completed"])

if __name__ == "__main__":
    unittest.main()
