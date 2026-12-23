import copy
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from adaptive_ml_lab.personal import store
from adaptive_ml_lab.personal.store import command, connect, initialize, uid
from adaptive_ml_lab.personal.workspace import (
    export,
    import_data,
    recommendations,
    snapshot,
    state,
)


class PersonalWorkspace(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "workspace.sqlite"
        initialize(self.path)
        self.c = connect(self.path)
        self.addCleanup(self.c.close)
        self.topic = "M001"

    def do(self, action, **kw):
        return command(self.c, action, kw, uid())

    def test_learn_restart_retry_and_rubric(self):
        self.assertEqual(len(state(self.c)["topic"]), 400)
        self.assertIsNone(state(self.c)["progress"][self.topic]["mean"])
        session = self.do("session", topic=self.topic, body="Proof")
        self.do("end", id=session)
        self.do("note", topic=self.topic, body="Notes")
        d = dict(
            topic=self.topic,
            score=9,
            possible=10,
            threshold=70,
            rubric="v1",
            eligible=True,
            mistake="sign",
            correction="reverse it",
        )
        key = uid()
        self.assertEqual(
            command(self.c, "attempt", d, key), command(self.c, "attempt", d, key)
        )
        with self.assertRaises(ValueError):
            command(self.c, "attempt", dict(d, score=6), key)
        self.do("attempt", **dict(d, score=0, eligible=False))
        self.do("status", topic=self.topic, status="completed")
        initialize(self.path)
        with closing(connect(self.path)) as reopened:
            p = state(reopened)["progress"][self.topic]
            self.assertEqual(p["n"], 1)
            self.assertAlmostEqual(p["mean"], 2 / 3)
            self.assertTrue(p["completed"] and p["due"])
        self.do("attempt", **dict(d, score=0, rubric="v2"))
        p = state(self.c)["progress"][self.topic]
        self.assertEqual((p["n"], p["mean"]), (1, 1 / 3))

    def test_recommendation_due_and_budget(self):
        self.do("revision", topic=self.topic, due="2020-01-01")
        rec = recommendations(self.c, 20)
        self.assertEqual(
            rec, [dict(topic=self.topic, reason="Review due 2020-01-01", minutes=20)]
        )
        self.do("revision", topic=self.topic, complete=True)
        self.assertFalse(state(self.c)["progress"][self.topic]["due"])

    def test_projects_independent_and_stale_edits(self):
        learning = state(self.c)["progress"]
        d = dict(title="A", status="active")
        p = self.do("project", **d)
        other = self.do("project", **dict(d, title="B"))
        m = self.do("milestone", project=p, title="Prototype")
        with self.assertRaises(sqlite3.IntegrityError):
            self.do("task", project=other, title="Wrong owner", milestone=m)
        task = self.do("task", project=p, milestone=m, title="Assess")
        self.do("link", project=p, topic=self.topic)
        self.do("task-status", project=p, id=task, done=True)
        for kind in ("note", "experiment", "error", "fix", "decision", "reference"):
            self.do(
                "entry",
                project=p,
                kind=kind,
                body="https://example.org" if kind == "reference" else kind,
            )
        self.do("project", project=p, version=1, **d)
        with self.assertRaises(ValueError):
            self.do("project", project=p, version=1, **d)
        with closing(connect(self.path)) as c:
            result = state(c)
            self.assertEqual(result["progress"], learning)
            self.assertEqual(result["task"][0]["done"], 1)
            self.assertEqual(len(result["project"]), 2)

    def test_academy_atomic_contract(self):
        d = dict(
            format="mastery-academy/1",
            package="demo.test",
            version=1,
            resources=[
                dict(
                    id="L",
                    topic=self.topic,
                    kind="lesson",
                    title="Fixture",
                    body="<script>plain text</script>",
                )
            ],
        )
        self.do("academy", **d)
        self.do("academy", **d)
        with self.assertRaises(ValueError):
            self.do(
                "academy",
                **dict(d, resources=[dict(d["resources"][0], body="changed")]),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.do(
                "academy",
                **dict(
                    d,
                    version=2,
                    resources=[
                        *d["resources"],
                        dict(d["resources"][0], id="bad", topic="X"),
                    ],
                ),
            )
        self.assertEqual(len(state(self.c)["resources"]), 1)
        self.do("academy", **dict(d, version=2))
        self.assertEqual(state(self.c)["resources"][0]["version"], 2)
        self.assertFalse(state(self.c)["activity"])

    def test_snapshot_merge_restore_rollback(self):
        self.do("note", topic=self.topic, body="Saved")
        bundle = export(self.c)
        dest = snapshot(self.c, self.path)
        self.do("note", topic=self.topic, body="Later")
        with closing(connect(dest)) as b:
            import_data(self.c, export(b), replace=True)
        self.assertEqual(export(self.c), bundle)
        import_data(self.c, bundle)
        self.assertEqual(export(self.c), bundle)
        bad = copy.deepcopy(bundle)
        bad["tables"]["activity"][0]["topic"] = "invalid"
        bad["checksum"] = store.digest(bad["tables"])
        with self.assertRaises(sqlite3.IntegrityError):
            import_data(self.c, bad, replace=True)
        self.assertEqual(export(self.c), bundle)

    def test_interrupted_write_and_migration(self):
        code = "import os,sqlite3,sys; c=sqlite3.connect(sys.argv[1]); c.execute('BEGIN IMMEDIATE'); c.execute('DELETE FROM activity'); os._exit(73)"
        self.do("note", topic=self.topic, body="Before crash")
        self.assertEqual(
            subprocess.run([sys.executable, "-c", code, str(self.path)]).returncode, 73
        )
        initialize(self.path)
        self.assertEqual(len(state(self.c)["activity"]), 1)
        files = Path(self.temp.name) / "migrations"
        files.mkdir()
        for f in store.MIGRATIONS.glob("*.sql"):
            (files / f.name).write_bytes(f.read_bytes())
        (files / "006_fault.sql").write_text(
            "CREATE TABLE stranded(i INTEGER);\nINVALID SQL;"
        )
        with patch.object(store, "MIGRATIONS", files), self.assertRaises(sqlite3.Error):
            initialize(self.path)
        self.assertFalse(
            self.c.execute(
                "SELECT 1 FROM sqlite_master WHERE name='stranded'"
            ).fetchone()
        )
        next_ver = len(list(store.MIGRATIONS.glob("*.sql"))) + 1
        self.assertTrue(list(self.path.parent.glob(f"before-migration-{next_ver}-*.sqlite")))
        self.assertEqual(len(state(self.c)["activity"]), 1)


class CorrectedProtocol(unittest.TestCase):
    def test_selection_and_cal_labels_excluded_from_tuning(self):
        from adaptive_ml_lab.cli import train_and_freeze_models
        from adaptive_ml_lab.ingestion import load_all_data
        from adaptive_ml_lab.splits import create_partitions

        data = load_all_data(store.ROOT / "data").cleaned_events
        part = create_partitions(data)
        ids = part.dev_spring.iloc[
            list(part.dev_cal_idx) + list(part.dev_select_idx)
        ].event_id
        mutated = data.copy()
        mask = mutated.event_id.isin(ids)
        mutated.loc[mask, "passed_current_attempt"] = (
            1 - mutated.loc[mask, "passed_current_attempt"]
        )
        a = train_and_freeze_models(data, train_only_cv=True)
        b = train_and_freeze_models(mutated, train_only_cv=True)
        self.assertEqual(a.cv_summary, b.cv_summary)
