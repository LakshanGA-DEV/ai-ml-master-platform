"""Read models, portable interchange and verified transactional recovery."""

import hashlib
import os
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime
from statistics import median
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass
from adaptive_ml_lab.recommender import pack_time_budget_dp
from urllib.parse import urlsplit

from scipy.stats import beta

from .store import LEGACY_TABLES_V5, TABLES, connect, initialize, day, digest, insert, require, rows, uid


def materials(c, topic):
    return rows(
        c,
        "SELECT r.* FROM resource r JOIN (SELECT package,max(version) AS version FROM academy GROUP BY package) USING(package,version) WHERE r.topic=? ORDER BY r.package,r.id",
        (topic,),
    )


def state(c):
    data = {
        t: rows(c, "SELECT * FROM " + t)
        for t in (
            "topic",
            "project",
            "task",
            "milestone",
            "entry",
            "project_topic",
            "academy",
        )
    }
    data["activity"] = rows(c, "SELECT * FROM activity ORDER BY at,id")
    data["run"] = rows(c, "SELECT id,at,status FROM run ORDER BY at DESC")
    data["resources"] = rows(
        c,
        "SELECT r.package,r.version,r.id,r.topic,r.title,r.kind FROM resource r JOIN (SELECT package,max(version) AS version FROM academy GROUP BY package) USING(package,version)",
    )
    # Safe student-facing interactive counts (NEVER queries or serializes academy_answer_key)
    data["academy_summary"] = {
        "questions_by_topic": {
            r["topic"]: r["cnt"]
            for r in rows(
                c,
                "SELECT q.topic, count(*) AS cnt FROM academy_question q JOIN (SELECT package, max(version) AS version FROM academy GROUP BY package) USING(package, version) GROUP BY q.topic",
            )
        },
        "lab_count": c.execute(
            "SELECT count(*) FROM academy_lab l JOIN (SELECT package, max(version) AS version FROM academy GROUP BY package) USING(package, version)"
        ).fetchone()[0],
        "capstone_count": c.execute(
            "SELECT count(*) FROM academy_capstone cp JOIN (SELECT package, max(version) AS version FROM academy GROUP BY package) USING(package, version)"
        ).fetchone()[0],
    }
    data["project_capstone"] = rows(c, "SELECT project, package, version, capstone_id FROM project_capstone")
    grouped = defaultdict(list)
    for r in data["activity"]:
        grouped[r["topic"]].append(r)
    data["progress"] = {}
    for t in data["topic"]:
        hist = grouped[t["id"]]
        attempts = [r for r in hist if r["kind"] == "attempt" and r["eligible"]]
        if attempts:
            ref = attempts[-1]
            attempts = [
                r
                for r in attempts
                if (r["rubric"], r["threshold"]) == (ref["rubric"], ref["threshold"])
            ]
        n = len(attempts)
        wins = sum(r["score"] * 100 >= r["threshold"] * r["possible"] for r in attempts)
        status = next((r for r in reversed(hist) if r["kind"] == "status"), {})
        revision = next((r for r in reversed(hist) if r["kind"] == "revision"), {})
        data["progress"][t["id"]] = dict(
            status=status.get("status", "pending"),
            completed=status.get("at") if status.get("status") == "completed" else None,
            n=n,
            mean=(1 + wins) / (2 + n) if n else None,
            interval=beta.ppf([0.025, 0.975], 1 + wins, 1 + n - wins).tolist()
            if n
            else None,
            due=revision.get("due"),
            latest=hist[-1]["at"] if hist else None,
            rubric=attempts[-1]["rubric"] if n else None,
        )
    return data


@dataclass
class ReviewCandidate:
    topic_id: str
    topological_rank: int
    base_difficulty: int
    estimated_minutes: int
    composite_priority_score: float
    reason: str


def recommendations(c, budget):
    require(1 <= budget <= 1440, "Budget must be 1–1440 minutes")
    s = state(c)
    parents = defaultdict(list)
    for a, b in c.execute("SELECT parent,child FROM edge"):
        parents[b].append(a)
    durations = defaultdict(list)
    mistakes = {}
    for r in s["activity"]:
        if r["ended"]:
            durations[r["topic"]].append(
                (
                    datetime.fromisoformat(r["ended"]) - datetime.fromisoformat(r["at"])
                ).total_seconds()
                / 60
            )
        if r["kind"] == "attempt":
            mistakes[r["topic"]] = r
    candidates = []
    for t in s["topic"]:
        i = t["id"]
        p = s["progress"][i]
        due = p["due"] and p["due"] <= date.today().isoformat()
        if due:
            priority, reason = 0, "Review due " + p["due"]
        elif p["status"] == "revision-needed":
            priority, reason = 1, "Marked revision-needed on " + p["latest"][:10]
        elif (
            i in mistakes
            and mistakes[i]["mistake"]
            and mistakes[i]["score"] * 100
            < mistakes[i]["threshold"] * mistakes[i]["possible"]
        ):
            attempt = mistakes[i]
            priority, reason = (
                2,
                "Mistake on " + attempt["at"][:10] + ": " + attempt["mistake"],
            )
        elif p["n"] and p["mean"] < 0.6:
            priority, reason = (
                2,
                f"{p['n']} eligible assessment(s), estimated pass probability {p['mean']:.0%}",
            )
        elif p["status"] == "in-progress":
            priority, reason = 3, "In progress; last record " + p["latest"][:10]
        elif p["status"] == "pending" and all(
            s["progress"][a]["status"] == "completed" for a in parents[i]
        ):
            priority, reason = 4, "Catalog-order starting suggestion"
        else:
            continue
        minutes = max(1, round(median(durations[i]))) if durations[i] else 20
        candidates.append(
            ReviewCandidate(i, t["position"], 0, minutes, 5 - priority, reason)
        )
    candidates.sort(
        key=lambda x: (-x.composite_priority_score, x.topological_rank, x.topic_id)
    )
    selected, _, _ = pack_time_budget_dp(candidates, budget)
    return [
        dict(topic=x.topic_id, reason=x.reason, minutes=x.estimated_minutes)
        for x in selected
    ]


def export(c):
    data = {t: rows(c, "SELECT * FROM " + t + " ORDER BY rowid") for t in TABLES}
    return dict(
        format="adaptive-workspace/1",
        catalog=digest(rows(c, "SELECT * FROM topic ORDER BY id")),
        tables=data,
        checksum=digest(data),
    )


def snapshot(c, path):
    dest = path.parent / (
        "backup-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uid() + ".sqlite"
    )
    temporary = dest.with_suffix(".partial")
    try:
        with closing(sqlite3.connect(temporary)) as other:
            c.backup(other)
            require(
                other.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
                "Backup integrity failure",
            )
        with temporary.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        dest.with_suffix(".sha256").write_text(checksum)
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)
    return dest


def verify_snapshot(path):
    checksum = path.with_suffix(".sha256")
    if checksum.exists():
        with path.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == checksum.read_text(),
                "Snapshot checksum mismatch",
            )


def read_snapshot(path):
    """Upgrade a verified private copy so earlier snapshots stay restorable."""
    require(path.is_file(), "Backup does not exist")
    verify_snapshot(path)
    with TemporaryDirectory() as directory:
        clone = Path(directory) / "workspace.sqlite"
        with (
            closing(
                sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            ) as source,
            closing(connect(clone)) as target,
        ):
            require(
                source.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
                "Damaged snapshot",
            )
            require(
                source.execute("SELECT count(*) FROM migration").fetchone()[0] > 0,
                "Unknown workspace format",
            )
            source.backup(target)
        initialize(clone)
        with closing(connect(clone)) as current:
            return export(current)


def validate_row(t, r):
    for k, v in r.items():
        if v is not None:
            if k in ("version", "done", "eligible", "human_review_count", "is_correlated_retry", "is_correct", "estimated_minutes"):
                require(type(v) is int and v >= 0, "Invalid integer " + k)
            elif k in ("score", "possible", "threshold", "auto_score", "auto_possible", "numeric_tolerance"):
                require(
                    type(v) in (float, int) and math.isfinite(v), "Invalid number " + k
                )
            else:
                require(isinstance(v, str), "Invalid text " + k)
    if "title" in r:
        require(r["title"].strip(), "A title is required")
    if t == "activity":
        allowed = {
            "session": {"ended"},
            "status": {"status"},
            "revision": {"due"},
            "attempt": {
                "session_id",
                "score",
                "possible",
                "threshold",
                "eligible",
                "rubric",
                "mistake",
                "correction",
            },
            "note": set(),
        }
        require(r["kind"] in allowed, "Unknown activity type")
        for k in set(r) - {"id", "kind", "topic", "at", "body"} - allowed[r["kind"]]:
            require(r[k] is None, "Unexpected field for " + r["kind"])

    for k in ("deadline", "due"):
        if r.get(k):
            day(r[k])
    for k in ("at", "ended"):
        if r.get(k):
            require(
                datetime.fromisoformat(r[k]).tzinfo is not None,
                "Expected timestamp with timezone",
            )
    if t == "activity":
        if r["kind"] == "attempt":
            require(
                isinstance(r["rubric"], str) and r["rubric"].strip(), "Missing rubric"
            )
    elif t == "receipt":
        json.loads(r["result"])
    elif t == "entry" and r["kind"] == "reference":
        require(
            urlsplit(r["body"]).scheme in ("https", "http")
            and urlsplit(r["body"]).hostname,
            "Invalid reference URL",
        )
    elif t == "run":
        result = json.loads(r["result"])
        require(isinstance(result, dict), "Invalid lab run")
        if r["status"] == "finished":
            require(
                isinstance(result.get("metrics"), dict)
                and isinstance(result.get("manifest"), dict),
                "Invalid experiment result",
            )


def import_data(c, bundle, replace=False):
    require(
        bundle.get("format") == "adaptive-workspace/1"
        and bundle.get("catalog") == digest(rows(c, "SELECT * FROM topic ORDER BY id")),
        "Format or catalog mismatch",
    )
    data = bundle["tables"]
    require(
        isinstance(data, dict)
        and set(data) in (set(TABLES), set(LEGACY_TABLES_V5))
        and digest(data) == bundle.get("checksum"),
        "Incomplete export or checksum mismatch",
    )
    with c:
        c.execute("BEGIN IMMEDIATE")
        if replace:
            for t in reversed(TABLES):
                c.execute("DELETE FROM " + t)
        for t in TABLES:
            info = rows(c, "PRAGMA table_info(" + t + ")")
            columns = {v["name"] for v in info}
            key = [v["name"] for v in info if v["pk"]]
            table_rows = data.get(t, [])
            require(isinstance(table_rows, list), "Invalid table records")
            for r in table_rows:
                require(
                    isinstance(r, dict) and set(r) == columns,
                    "Invalid " + t + " columns",
                )
                require(all(r[k] is not None for k in key), "Missing primary key")
                validate_row(t, r)
                old = c.execute(
                    "SELECT * FROM "
                    + t
                    + " WHERE "
                    + " AND ".join(k + "=?" for k in key),
                    tuple(r[k] for k in key),
                ).fetchone()
                if old:
                    require(dict(old) == r, "Conflicting " + t + " record")
                else:
                    insert(c, t, r)
        require(
            not c.execute("PRAGMA foreign_key_check").fetchall(), "Invalid references"
        )
        c.execute("UPDATE run SET status='interrupted' WHERE status='running'")
