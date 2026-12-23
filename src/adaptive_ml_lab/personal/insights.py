"""Read-only, local study evidence summaries and safe portable progress CSV.

No data is inferred from synthetic ML predictions. Session time represents
explicitly closed sessions, and related quiz retakes are excluded from
independent-evidence statistics.
"""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone

from .store import require
from .workspace import state

PERIODS = (7, 30, 90)
MAX_SESSION_HOURS = 12


def _timestamp(value: str) -> datetime:
    when = datetime.fromisoformat(value)
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _safe_csv_text(value: object) -> str:
    """Defend exported spreadsheet cells against CSV formula injection."""
    text = "" if value is None else str(value)
    if text.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n")):
        return "'" + text
    return text


def study_insights(c, days: int = 30, *, as_of: datetime | None = None) -> dict:
    require(type(days) is int and days in PERIODS, "Days must be 7, 30, or 90")
    now = as_of if as_of is not None else datetime.now().astimezone()
    require(now.tzinfo is not None, "An aware local time is required")
    tz = now.tzinfo
    today = now.date()
    first = today - timedelta(days=days - 1)
    start = datetime.combine(first, time.min, tzinfo=tz)

    daily = {
        (first + timedelta(days=i)).isoformat(): {
            "day": (first + timedelta(days=i)).isoformat(),
            "study_seconds": 0.0,
            "sessions": 0,
            "assessments": 0,
        }
        for i in range(days)
    }
    excluded_long_sessions = 0
    open_sessions = 0

    for r in c.execute("SELECT at,ended FROM activity WHERE kind='session'"):
        if r["ended"] is None:
            open_sessions += 1
            continue
        began = _timestamp(r["at"]).astimezone(tz)
        ended = _timestamp(r["ended"]).astimezone(tz)
        elapsed = (ended - began).total_seconds()
        if elapsed <= 0:
            continue
        if elapsed > MAX_SESSION_HOURS * 3600:
            excluded_long_sessions += 1
            continue
        # Split genuinely cross-midnight sessions across calendar dates, keeping
        # the report accurate for the last 7/30/90 local calendar days.
        cursor = max(began, start)
        limit = min(ended, now)
        while cursor < limit:
            key = cursor.date().isoformat()
            tomorrow = datetime.combine(cursor.date() + timedelta(days=1), time.min, tzinfo=tz)
            segment_end = min(limit, tomorrow)
            if key in daily:
                daily[key]["study_seconds"] += (segment_end - cursor).total_seconds()
            cursor = segment_end
        if began.date().isoformat() in daily and began <= now:
            daily[began.date().isoformat()]["sessions"] += 1

    eligible_assessments = 0
    practice_assessments = 0
    for r in c.execute("SELECT at,eligible FROM activity WHERE kind='attempt'"):
        at = _timestamp(r["at"]).astimezone(tz)
        if start <= at <= now:
            key = at.date().isoformat()
            if r["eligible"]:
                eligible_assessments += 1
                daily[key]["assessments"] += 1
            else:
                practice_assessments += 1

    # Aggregate objective quiz performance from independent quiz sessions only.
    # Manual assessment activity has no quiz_session row and is not mislabeled
    # as Academy question-level performance.
    objective_score = 0.0
    objective_possible = 0.0
    human_review_questions = 0
    correlated_quiz_retakes = 0
    for r in c.execute(
        "SELECT submitted_at,auto_score,auto_possible,human_review_count,is_correlated_retry FROM quiz_session"
    ):
        at = _timestamp(r["submitted_at"]).astimezone(tz)
        if start <= at <= now:
            if r["is_correlated_retry"]:
                correlated_quiz_retakes += 1
            else:
                objective_score += float(r["auto_score"])
                objective_possible += float(r["auto_possible"])
                human_review_questions += int(r["human_review_count"])

    snapshot = state(c)
    by_track = defaultdict(lambda: {"total": 0, "completed": 0, "assessed": 0})
    for topic in snapshot["topic"]:
        group = by_track[topic["track"]]
        group["total"] += 1
        progress = snapshot["progress"][topic["id"]]
        group["completed"] += progress["status"] == "completed"
        group["assessed"] += progress["n"] > 0

    due = sum(
        p["due"] is not None and p["due"] <= today.isoformat()
        for p in snapshot["progress"].values()
    )
    active_projects = sum(
        x["status"] in ("active", "planned") for x in snapshot["project"]
    )
    return {
        "period_days": days,
        "first_day": first.isoformat(),
        "last_day": today.isoformat(),
        "study_minutes": round(sum(x["study_seconds"] for x in daily.values()) / 60, 1),
        "closed_sessions": sum(x["sessions"] for x in daily.values()),
        "open_sessions": open_sessions,
        "excluded_long_sessions": excluded_long_sessions,
        "eligible_assessments": eligible_assessments,
        "practice_assessments": practice_assessments,
        "correlated_quiz_retakes": correlated_quiz_retakes,
        "objective_accuracy": round(objective_score / objective_possible, 4) if objective_possible else None,
        "objective_questions": round(objective_possible, 2),
        "human_review_questions": human_review_questions,
        "topics_completed": sum(p["status"] == "completed" for p in snapshot["progress"].values()),
        "topics_assessed": sum(p["n"] > 0 for p in snapshot["progress"].values()),
        "revisions_due": due,
        "active_projects": active_projects,
        "by_track": [{"track": name, **values} for name, values in sorted(by_track.items())],
        "daily": [
            {"day": x["day"], "study_minutes": round(x["study_seconds"] / 60, 1),
             "sessions": x["sessions"], "assessments": x["assessments"]}
            for x in daily.values()
        ],
        "methodology": (
            "Only saved records are counted. Time comes from closed study sessions "
            "(sessions longer than 12 hours excluded). Independent assessment counts "
            "exclude correlated practice retakes. Completed means manually marked completed, "
            "not demonstrated mastery. Synthetic model predictions are not included."
        ),
    }


def progress_csv(c) -> str:
    """Export a 400-row topic summary without notes, answer keys, or tokens."""
    snapshot = state(c)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow([
        "Topic ID", "Track", "Topic title", "Status", "Eligible assessments",
        "Estimated pass probability", "95% lower", "95% upper", "Revision due", "Last activity",
    ])
    for topic in sorted(snapshot["topic"], key=lambda t: (t["position"], t["id"])):
        p = snapshot["progress"][topic["id"]]
        confidence = p["interval"] or (None, None)
        writer.writerow([
            _safe_csv_text(topic["id"]), _safe_csv_text(topic["track"]),
            _safe_csv_text(topic["title"]), _safe_csv_text(p["status"]), p["n"],
            "" if p["mean"] is None else round(p["mean"], 4),
            "" if confidence[0] is None else round(confidence[0], 4),
            "" if confidence[1] is None else round(confidence[1], 4),
            _safe_csv_text(p["due"]), _safe_csv_text(p["latest"]),
        ])
    return output.getvalue()
