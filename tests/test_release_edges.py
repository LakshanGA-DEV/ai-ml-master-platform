import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from adaptive_ml_lab.personal import store
from adaptive_ml_lab.personal.workspace import (
    export,
    import_data,
    snapshot,
    state,
    verify_snapshot,
)


class ReleaseEdges(unittest.TestCase):
    def test_upgrade_previous_schema_preserves_user_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "workspace.sqlite"
            prior = root / "migrations"
            prior.mkdir()
            for f in sorted(store.MIGRATIONS.glob("*.sql"))[:3]:
                (prior / f.name).write_bytes(f.read_bytes())
            with patch.object(store, "MIGRATIONS", prior):
                store.initialize(path)
            with closing(store.connect(path)) as c:
                store.command(
                    c, "note", dict(topic="M001", body="before upgrade"), store.uid()
                )
                project = store.command(
                    c, "project", dict(title="my project", status="active"), store.uid()
                )
                store.command(
                    c,
                    "milestone",
                    dict(project=project, title="Milestone"),
                    store.uid(),
                )
            store.initialize(path)
            with closing(store.connect(path)) as c:
                s = state(c)
                self.assertEqual(s["activity"][0]["body"], "before upgrade")
                self.assertIsNone(s["activity"][0]["session_id"])
                self.assertEqual(s["milestone"][0]["done"], 0)
                self.assertEqual(
                    c.execute("SELECT count(*) FROM migration").fetchone()[0],
                    len(list(store.MIGRATIONS.glob("*.sql"))),
                )

    def test_import_numeric_roundtrip_and_killed_restore(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "workspace.sqlite"
            store.initialize(path)
            with closing(store.connect(path)) as c:
                session = store.command(c, "session", dict(topic="M001"), store.uid())
                store.command(
                    c,
                    "attempt",
                    dict(
                        topic="M001",
                        score=30,
                        possible=100,
                        threshold=70,
                        rubric="a",
                        eligible=True,
                    ),
                    store.uid(),
                )
                self.assertEqual(
                    c.execute(
                        "SELECT session_id FROM activity WHERE kind='attempt'"
                    ).fetchone()[0],
                    session,
                )
                bundle = export(c)
                converted = json.loads(
                    json.dumps(bundle),
                    parse_float=lambda n: (
                        int(float(n)) if float(n).is_integer() else float(n)
                    ),
                )
                import_data(c, converted)
                self.assertEqual(export(c), bundle)
                snap = snapshot(c, path)
                verify_snapshot(snap)
                snap.with_suffix(".sha256").write_text("mismatch")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    verify_snapshot(snap)
                source = Path(d) / "portable.json"
                source.write_text(json.dumps(bundle))
                store.command(
                    c,
                    "note",
                    dict(topic="M001", body="present before restore"),
                    store.uid(),
                )
                before = export(c)
            code = """
import json,os,sys
from adaptive_ml_lab.personal.store import connect
from adaptive_ml_lab.personal.workspace import import_data
c=connect(sys.argv[1])
def interrupt(sql):
    if sql.startswith("INSERT INTO activity"):
        os._exit(74)
c.set_trace_callback(interrupt)
import_data(c,json.load(open(sys.argv[2])),replace=True)
"""
            status = subprocess.run(
                [sys.executable, "-c", code, str(path), str(source)]
            ).returncode
            self.assertEqual(status, 74)
            with closing(store.connect(path)) as c:
                self.assertEqual(export(c), before)
                self.assertEqual(
                    c.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                )
