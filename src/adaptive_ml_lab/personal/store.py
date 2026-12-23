"""Transactional local personal workspace; each command is one unit of work."""

import csv
import hashlib
import json
import math
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit


from adaptive_ml_lab.config import default_repo_root

ROOT = default_repo_root()
DEFAULT_PACKAGE = "mastery.academy"
# The second name keeps older exported lesson files importable.
IMPORT_FORMATS = ("mastery-academy/1", "neon-academy/1")
MIGRATIONS = Path(__file__).with_name("migrations")
LEGACY_TABLES_V5 = (
    "activity",
    "project",
    "milestone",
    "task",
    "entry",
    "project_topic",
    "run",
    "academy",
    "resource",
    "receipt",
)
TABLES = (
    "activity",
    "project",
    "milestone",
    "task",
    "entry",
    "project_topic",
    "run",
    "academy",
    "resource",
    "academy_question",
    "academy_answer_key",
    "quiz_session",
    "quiz_response",
    "academy_lab",
    "lab_progress",
    "academy_capstone",
    "project_capstone",
    "receipt",
)
STATUSES = ("pending", "in-progress", "completed", "revision-needed")


def now():
    return datetime.now(timezone.utc).isoformat()


def uid():
    return uuid.uuid4().hex


def digest(obj):
    # JSON decoders in browsers serialize 30.0 as 30. Both are the same score.
    def normalized(value):
        if isinstance(value, dict):
            return {k: normalized(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalized(v) for v in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    return hashlib.sha256(
        json.dumps(normalized(obj), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def field(d, k, required=True):
    v = d.get(k, "")
    require(isinstance(v, str) and len(v) <= 100000, "Invalid " + k)
    v = v.strip()
    require(v or not required, "Enter " + k)
    return v


def day(v):
    return date.fromisoformat(v).isoformat() if v else None


def connect(path):
    c = sqlite3.connect(path, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


def initialize(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(connect(path)) as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute(
            "CREATE TABLE IF NOT EXISTS migration(version INTEGER PRIMARY KEY,checksum TEXT NOT NULL)"
        )
        files = sorted(MIGRATIONS.glob("*.sql"))
        applied = dict(c.execute("SELECT version,checksum FROM migration"))
        require(
            set(applied) <= set(range(1, len(files) + 1)),
            "Database requires a newer application",
        )
        for i, f in enumerate(files, 1):
            checksum = hashlib.sha256(f.read_bytes()).hexdigest()
            if i in applied:
                require(applied[i] == checksum, "Migration checksum mismatch")
                continue
            if applied:
                backup = path.with_name(
                    "before-migration-" + str(i) + "-" + uid() + ".sqlite"
                )
                with closing(sqlite3.connect(backup)) as b:
                    c.backup(b)
            with c:
                c.execute("BEGIN IMMEDIATE")
                stmt = ""
                for line in f.read_text().splitlines(keepends=True):
                    stmt += line
                    if sqlite3.complete_statement(stmt):
                        c.execute(stmt)
                        stmt = ""
                require(not stmt.strip(), "Incomplete migration statement")
                if i == 1:
                    with (ROOT / "data/curriculum_400.csv").open() as stream:
                        c.executemany(
                            "INSERT INTO topic VALUES(?,?,?,?)",
                            [
                                (
                                    r["topic_id"],
                                    r["topic_name"],
                                    r["track"],
                                    int(r["relative_order"]),
                                )
                                for r in csv.DictReader(stream)
                            ],
                        )
                    with (ROOT / "data/prerequisite_edges_seed.csv").open() as stream:
                        c.executemany(
                            "INSERT INTO edge VALUES(?,?)",
                            [tuple(r.values()) for r in csv.DictReader(stream)],
                        )
                c.execute("INSERT INTO migration VALUES(?,?)", (i, checksum))
        require(
            c.execute("SELECT count(*) FROM topic").fetchone()[0] == 400,
            "Catalog count mismatch",
        )
        require(
            not c.execute("PRAGMA foreign_key_check").fetchall(),
            "Broken record references",
        )


def rows(c, query, args=()):
    return [dict(r) for r in c.execute(query, args)]


def insert(c, table, obj):
    cols = list(obj)
    c.execute(
        f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
        tuple(obj.values()),
    )


def record(c, topic, kind, **values):
    ident = uid()
    insert(c, "activity", dict(id=ident, topic=topic, kind=kind, at=now(), **values))
    return ident


def log(c, p, kind, body, related=None):
    insert(
        c,
        "entry",
        dict(id=uid(), project=p, at=now(), kind=kind, body=body, related=related),
    )


def command(c, action, d, key):
    require(re.fullmatch(r"[a-zA-Z0-9-]{8,80}", key or ""), "Invalid submission ID")
    sig = digest([action, d])
    c.execute("BEGIN IMMEDIATE")
    with c:
        prev = c.execute(
            "SELECT digest,result FROM receipt WHERE id=?", (key,)
        ).fetchone()
        if prev:
            require(prev[0] == sig, "Conflicting submission ID")
            return json.loads(prev[1])
        result = apply(c, action, d)
        c.execute("INSERT INTO receipt VALUES(?,?,?)", (key, sig, json.dumps(result)))
        return result


def apply(c, a, d):
    topic = d.get("topic")
    p = d.get("project")
    if a == "status":
        require(d.get("status") in STATUSES, "Invalid status")
        return record(c, topic, a, status=d["status"])
    if a == "note":
        return record(c, topic, a, body=field(d, "body"))
    if a == "session":
        return record(c, topic, a, body=field(d, "body", False))
    if a == "end":
        require(
            c.execute(
                "UPDATE activity SET ended=? WHERE id=? AND kind='session' AND ended IS NULL",
                (now(), d["id"]),
            ).rowcount,
            "Session already closed",
        )
    elif a == "attempt":
        score, possible, threshold = (
            float(d[k]) for k in ("score", "possible", "threshold")
        )
        require(
            all(map(math.isfinite, (score, possible, threshold)))
            and 0 <= score <= possible
            and possible > 0
            and 0 <= threshold <= 100,
            "Invalid score or pass threshold",
        )
        eligible = d.get("eligible") is True
        active = c.execute(
            "SELECT id FROM activity WHERE topic=? AND kind='session' AND ended IS NULL",
            (topic,),
        ).fetchone()
        ident = record(
            c,
            topic,
            a,
            session_id=active[0] if active else None,
            score=score,
            possible=possible,
            threshold=threshold,
            rubric=field(d, "rubric"),
            eligible=int(eligible),
            mistake=field(d, "mistake", False),
            correction=field(d, "correction", False),
        )
        if eligible:
            passed = 100 * score >= threshold * possible
            record(
                c,
                topic,
                "revision",
                due=(date.today() + timedelta(days=7 if passed else 1)).isoformat(),
                body="Assessment " + ident,
            )
        return ident
    elif a == "revision":
        require(day(d.get("due")) or d.get("complete") is True, "Choose a due date")
        return record(
            c,
            topic,
            a,
            due=day(d.get("due")) or "",
            body=field(d, "body", False) or "Manual review",
        )
    elif a == "project":
        ident = p or uid()
        vals = dict(
            title=field(d, "title"),
            objectives=field(d, "objectives", False),
            description=field(d, "description", False),
            stack=field(d, "stack", False),
            status=field(d, "status"),
            deadline=day(d.get("deadline")),
        )
        if p:
            require(
                c.execute(
                    "UPDATE project SET "
                    + ",".join(k + "=?" for k in vals)
                    + ",version=version+1 WHERE id=? AND version=?",
                    (*vals.values(), p, d["version"]),
                ).rowcount,
                "Project changed. Reload before editing.",
            )
        else:
            insert(c, "project", dict(id=ident, version=1, **vals))
        log(
            c, ident, "change", "Project saved: " + json.dumps(vals, ensure_ascii=False)
        )
        return ident
    elif a in ("milestone", "task"):
        vals = dict(
            id=uid(),
            project=p,
            title=field(d, "title"),
            deadline=day(d.get("deadline")),
        )
        if a == "task":
            vals.update(done=0, milestone=d.get("milestone") or None)
        insert(c, a, vals)
        log(c, p, "change", a.title() + " created: " + vals["title"])
        return vals["id"]
    elif a in ("edit-task", "edit-milestone"):
        table = "task" if a == "edit-task" else "milestone"
        old = c.execute(
            "SELECT * FROM " + table + " WHERE id=? AND project=?", (d["id"], p)
        ).fetchone()
        require(
            old is not None and d.get("original") == dict(old),
            "Item changed. Reload before editing.",
        )
        values = dict(title=field(d, "title"), deadline=day(d.get("deadline")))
        if table == "task":
            values["milestone"] = d.get("milestone") or None
        else:
            require(type(d.get("done")) is bool, "Invalid milestone status")
            values["done"] = int(d["done"])
        c.execute(
            "UPDATE "
            + table
            + " SET "
            + ",".join(k + "=?" for k in values)
            + " WHERE project=? AND id=?",
            (*values.values(), p, d["id"]),
        )
        log(
            c,
            p,
            "change",
            table.title() + " updated: " + json.dumps(values, ensure_ascii=False),
        )
    elif a == "task-status":
        require(d.get("done") in (True, False), "Invalid task state")
        require(
            c.execute(
                "UPDATE task SET done=? WHERE project=? AND id=? AND done<>?",
                (d["done"], p, d["id"], d["done"]),
            ).rowcount,
            "Task changed. Refresh.",
        )
        log(c, p, "change", ("Completed " if d["done"] else "Reopened ") + d["id"])
    elif a == "entry":
        kind = field(d, "kind")
        body = field(d, "body")
        if kind == "reference":
            require(
                urlsplit(body).scheme in ("https", "http") and urlsplit(body).hostname,
                "Enter an HTTP(S) reference",
            )
        log(c, p, kind, body, d.get("related") or None)
    elif a == "link":
        c.execute("INSERT INTO project_topic VALUES(?,?)", (p, topic))
    elif a == "academy":
        return academy(c, d)
    elif a == "academy-sync":
        from .academy_service import import_academy_directory
        academy_dir = Path(d["directory"]) if d.get("directory") else (ROOT / "academy_content")
        return import_academy_directory(
            c,
            academy_dir,
            package=d.get("package", DEFAULT_PACKAGE),
            version=int(d.get("version", 1)),
        )
    elif a == "quiz-submit":
        from .academy_service import submit_topic_quiz
        return submit_topic_quiz(c, d)
    elif a == "lab-progress":
        from .academy_service import update_lab_progress
        return update_lab_progress(c, d)
    elif a == "capstone-project":
        from .academy_service import create_project_from_capstone
        return create_project_from_capstone(c, d)
    elif a == "lab":
        require(
            d.get("recipe", "benchmark") in ("benchmark", "development"),
            "Invalid experiment",
        )
        require(
            float(d.get("regularization", 2)) in (0.5, 2, 10, 25),
            "Invalid regularization",
        )
        ident = uid()
        c.execute("INSERT INTO run VALUES(?,?,?,?)", (ident, now(), "running", "{}"))
        return ident
    else:
        raise ValueError("Unknown action")


def academy(c, d):
    require(
        set(d) == {"format", "package", "version", "resources"}
        and d["format"] in IMPORT_FORMATS,
        "Unsupported academy manifest",
    )
    package = field(d, "package")
    require(
        re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,79}", package), "Invalid package identifier"
    )
    version = d["version"]
    require(type(version) is int and version > 0, "Invalid content version")
    old = c.execute(
        "SELECT max(version) FROM academy WHERE package=?", (package,)
    ).fetchone()[0]
    sig = digest(d)
    row = c.execute(
        "SELECT digest FROM academy WHERE package=? AND version=?", (package, version)
    ).fetchone()
    if row:
        require(row[0] == sig, "Published version conflicts with existing content")
        return version
    require(old is None or version > old, "Version must advance")
    if old is not None:
        require(not any(c.execute(f"SELECT 1 FROM {table} WHERE package=? AND version=? LIMIT 1", (package, old)).fetchone()
                        for table in ("academy_question", "academy_lab", "academy_capstone")),
                "Use a cumulative structured Academy update for this package")
    require(
        isinstance(d["resources"], list) and 0 < len(d["resources"]) <= 10000,
        "Invalid resource count",
    )
    c.execute("INSERT INTO academy VALUES(?,?,?)", (package, version, sig))
    for r in d["resources"]:
        keys = ("id", "topic", "kind", "title", "body")
        require(isinstance(r, dict) and set(r) == set(keys), "Invalid resource fields")
        c.execute(
            "INSERT INTO resource VALUES(?,?,?,?,?,?,?)",
            (package, version, *(field(r, k) for k in keys)),
        )
    return version
