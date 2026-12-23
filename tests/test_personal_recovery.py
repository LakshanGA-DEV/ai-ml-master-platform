import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from adaptive_ml_lab.personal.store import command, connect, initialize, uid
from adaptive_ml_lab.personal.workspace import export, snapshot, state
from adaptive_ml_lab.personal.recover import recover


class Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "live" / "workspace.sqlite"
        initialize(self.db)

    def test_cold_rebuild_and_duplicate_retry_race(self):
        key = uid()

        def submit(_):
            with closing(connect(self.db)) as conn:
                return command(conn, "note", dict(topic="M001", body="Durable"), key)

        with ThreadPoolExecutor(max_workers=5) as workers:
            ids = list(workers.map(submit, range(10)))
        self.assertEqual(len(set(ids)), 1)
        with closing(connect(self.db)) as c:
            original = export(c)
            snap = snapshot(c, self.db)
        dest = Path(self.tmp.name) / "recovered"
        new = recover(snap, dest)
        with closing(connect(new)) as c:
            self.assertEqual(export(c), original)
        with self.assertRaises(FileExistsError):
            recover(snap, dest)
        invalid = Path(self.tmp.name) / "bad.sqlite"
        invalid.write_bytes(b"invalid backup")
        with self.assertRaises(sqlite3.DatabaseError):
            recover(invalid, Path(self.tmp.name) / "bad-output")
        self.assertFalse((Path(self.tmp.name) / "bad-output").exists())

    def test_edits_and_versioned_milestone(self):
        with closing(connect(self.db)) as c:
            p = command(c, "project", dict(title="Demo", status="active"), uid())
            m = command(c, "milestone", dict(project=p, title="Milestone"), uid())
            old = state(c)["milestone"][0]
            payload = dict(
                project=p,
                id=m,
                title="Updated",
                deadline="2027-01-01",
                done=True,
                original=old,
            )
            command(c, "edit-milestone", payload, uid())
            with self.assertRaises(ValueError):
                command(c, "edit-milestone", payload, uid())
            self.assertEqual(state(c)["milestone"][0]["done"], 1)

    def test_full_database_write_rolls_back(self):
        with closing(connect(self.db)) as c:
            original = export(c)
            size = c.execute("PRAGMA page_count").fetchone()[0]
            c.execute("PRAGMA max_page_count=" + str(size))
            with self.assertRaisesRegex(sqlite3.OperationalError, "full"):
                command(c, "note", dict(topic="M001", body="a" * 100000), uid())
            self.assertEqual(export(c), original)
