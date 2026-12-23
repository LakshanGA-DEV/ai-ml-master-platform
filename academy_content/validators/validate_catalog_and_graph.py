"""Validator 1: Catalog 400/280/80 integrity, ID uniqueness, and DAG acyclicity."""

from __future__ import annotations

import csv
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


def _is_acyclic(nodes: set[str], edges: list[tuple[str, str]]) -> tuple[bool, list[str]]:
    indeg = {n: 0 for n in nodes}
    adj: dict[str, list[str]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(sorted(n for n, d in indeg.items() if d == 0))
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if visited == len(nodes):
        return True, []
    return False, sorted(n for n, d in indeg.items() if d > 0)


def validate_catalog_and_graph(academy_root: Path, authoritative_csv: Path | None = None) -> dict[str, Any]:
    errors: list[str] = []
    cat_csv = academy_root / "catalog" / "topics_400.csv"
    prio_json = academy_root / "catalog" / "topic_prioritization.json"
    ver_edges_csv = academy_root / "prerequisite_maps" / "verified_seed_edges.csv"
    prop_edges_csv = academy_root / "prerequisite_maps" / "proposed_curriculum_edges.csv"

    with cat_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    topic_ids = [r["topic_id"] for r in rows]
    unique_ids = set(topic_ids)
    if len(rows) != 400 or len(unique_ids) != 400:
        errors.append(f"Expected 400 unique topics, found {len(rows)} rows / {len(unique_ids)} unique.")

    # Verify verbatim preservation against authoritative curriculum_400.csv if provided
    if authoritative_csv and authoritative_csv.exists():
        with authoritative_csv.open(newline="", encoding="utf-8") as f:
            auth_map = {r["topic_id"]: (r["track"], r["topic_name"]) for r in csv.DictReader(f)}
        for r in rows:
            tid = r["topic_id"]
            if tid not in auth_map:
                errors.append(f"Unknown topic_id {tid} not in authoritative catalog.")
            elif (r["track"], r["topic_name"]) != auth_map[tid]:
                errors.append(f"Modified topic metadata for {tid}: {r['topic_name']} != {auth_map[tid][1]}")

    # Check exact 280 deep-dive (including 80 worked_derivation) and 80 worked_derivation counts
    deriv_cnt = sum(1 for r in rows if r["depth_tier"] == "worked_derivation")
    deep_total_cnt = sum(1 for r in rows if r["depth_tier"] in ("deep_dive", "worked_derivation"))
    if deep_total_cnt != 280:
        errors.append(f"Expected exactly 280 deep-dive topics (incl. derivations), got {deep_total_cnt}.")
    if deriv_cnt != 80:
        errors.append(f"Expected exactly 80 worked-derivation topics, got {deriv_cnt}.")

    prio = json.loads(prio_json.read_text(encoding="utf-8"))
    if prio.get("target_total_questions", 0) < 1280:
        errors.append(f"Target question count {prio.get('target_total_questions')} < 1280.")

    # Validate verified & proposed prerequisite graphs
    with ver_edges_csv.open(newline="", encoding="utf-8") as f:
        ver_rows = list(csv.DictReader(f))
    with prop_edges_csv.open(newline="", encoding="utf-8") as f:
        prop_rows = list(csv.DictReader(f))

    ver_edges = [(r["prerequisite_topic_id"], r["dependent_topic_id"]) for r in ver_rows]
    prop_edges = [(r["prerequisite_topic_id"], r["dependent_topic_id"]) for r in prop_rows]

    for label, elist in [("verified_seed", ver_edges), ("proposed", prop_edges)]:
        if len(elist) != len(set(elist)):
            errors.append(f"Duplicate edges found in {label}.")
        for u, v in elist:
            if u not in unique_ids or v not in unique_ids:
                errors.append(f"Invalid topic reference in {label} edge: {u} -> {v}")

    if len(ver_edges) != 60:
        errors.append(f"Expected 60 verified seed edges, got {len(ver_edges)}.")

    ok_ver, cyc_ver = _is_acyclic(unique_ids, ver_edges)
    if not ok_ver:
        errors.append(f"Verified seed DAG has cycle: {cyc_ver[:10]}")

    ok_all, cyc_all = _is_acyclic(unique_ids, ver_edges + prop_edges)
    if not ok_all:
        errors.append(f"Combined verified+proposed DAG has cycle: {cyc_all[:10]}")

    return {
        "validator": "validate_catalog_and_graph",
        "passed": len(errors) == 0,
        "topics_verified": len(unique_ids),
        "deep_dive_count": deep_total_cnt,
        "worked_derivation_count": deriv_cnt,
        "verified_edges": len(ver_edges),
        "proposed_edges": len(prop_edges),
        "target_questions": prio.get("target_total_questions"),
        "errors": errors,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = validate_catalog_and_graph(root)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)
