"""Partial prerequisite DAG validation, Kahn's topological sort, and readiness states."""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import pandas as pd

PrereqStatus = Literal["known_ready", "known_blocked", "unknown_catalog_only"]


@dataclass(frozen=True)
class TopicReadiness:
    """Explicit 3-state prerequisite readiness evaluation for a topic."""

    topic_id: str
    status: PrereqStatus
    unmet_prerequisites: tuple[str, ...]
    met_prerequisites: tuple[str, ...]
    prereq_graph_coverage: Literal["lab_dag_seed", "missing"]


class CurriculumDAG:
    """Validated Directed Acyclic Graph for the 56-topic experimental lab."""

    def __init__(self, lab_topic_ids: set[str], edges_df: pd.DataFrame) -> None:
        self.lab_nodes: frozenset[str] = frozenset(lab_topic_ids)
        self.adj: dict[str, list[str]] = {n: [] for n in self.lab_nodes}
        self.rev_adj: dict[str, list[str]] = {n: [] for n in self.lab_nodes}

        for _, row in edges_df.iterrows():
            u = str(row["prerequisite_topic_id"])
            v = str(row["dependent_topic_id"])
            if u not in self.lab_nodes or v not in self.lab_nodes:
                raise ValueError(f"Edge ({u} -> {v}) references node outside lab_nodes.")
            if u == v:
                raise ValueError(f"Self-loop detected on topic {u}.")
            self.adj[u].append(v)
            self.rev_adj[v].append(u)

        for n in self.lab_nodes:
            self.adj[n].sort()
            self.rev_adj[n].sort()

        self.topological_order: tuple[str, ...] = tuple(self._kahn_topological_sort())
        self.topological_rank: dict[str, int] = {
            tid: idx for idx, tid in enumerate(self.topological_order)
        }
        self._depths: dict[str, int] = self._compute_depths()
        self._descendants_cache: dict[str, frozenset[str]] = {
            n: self._compute_descendants(n) for n in self.lab_nodes
        }

    def _kahn_topological_sort(self) -> list[str]:
        """Deterministic Kahn's algorithm using a min-heap (O((V+E) log V))."""
        indegree: dict[str, int] = {n: len(self.rev_adj[n]) for n in self.lab_nodes}
        heap: list[str] = [n for n, d in indegree.items() if d == 0]
        heapq.heapify(heap)

        order: list[str] = []
        while heap:
            u = heapq.heappop(heap)
            order.append(u)
            for v in self.adj[u]:
                indegree[v] -= 1
                if indegree[v] == 0:
                    heapq.heappush(heap, v)

        if len(order) != len(self.lab_nodes):
            cycle_nodes = sorted(n for n, d in indegree.items() if d > 0)
            raise ValueError(f"Prerequisite graph contains a cycle involving nodes: {cycle_nodes}")
        return order

    def _compute_depths(self) -> dict[str, int]:
        depths: dict[str, int] = {}
        for u in self.topological_order:
            preds = self.rev_adj[u]
            depths[u] = 0 if not preds else 1 + max(depths[p] for p in preds)
        return depths

    def _compute_descendants(self, start: str) -> frozenset[str]:
        visited: set[str] = set()
        stack = list(self.adj[start])
        while stack:
            curr = stack.pop()
            if curr not in visited:
                visited.add(curr)
                stack.extend(self.adj[curr])
        return frozenset(visited)

    def prerequisites_of(self, topic_id: str) -> tuple[str, ...]:
        """Return direct prerequisites for a lab topic."""
        return tuple(self.rev_adj.get(topic_id, ()))

    def descendants_of(self, topic_id: str) -> frozenset[str]:
        """Return all transitive downstream topics unlocked by topic_id."""
        return self._descendants_cache.get(topic_id, frozenset())

    def depth_of(self, topic_id: str) -> int:
        """Return longest prerequisite chain length leading to topic_id."""
        return self._depths[topic_id]

    def unlock_centrality(self) -> dict[str, float]:
        """Normalized downstream unlock centrality in [0, 1] for every lab topic."""
        counts = {n: len(self._descendants_cache[n]) for n in self.lab_nodes}
        max_c = max(counts.values()) if counts else 1
        denom = float(max_c) if max_c > 0 else 1.0
        return {n: counts[n] / denom for n in self.lab_nodes}

    def evaluate_readiness(
        self,
        topic_id: str,
        learner_topic_accuracy: dict[str, float],
        ready_threshold: float = 0.60,
    ) -> TopicReadiness:
        """Classify a topic into known_ready, known_blocked, or unknown_catalog_only."""
        if topic_id not in self.lab_nodes:
            return TopicReadiness(
                topic_id=topic_id,
                status="unknown_catalog_only",
                unmet_prerequisites=(),
                met_prerequisites=(),
                prereq_graph_coverage="missing",
            )

        direct_prereqs = self.prerequisites_of(topic_id)
        if not direct_prereqs:
            return TopicReadiness(
                topic_id=topic_id,
                status="known_ready",
                unmet_prerequisites=(),
                met_prerequisites=(),
                prereq_graph_coverage="lab_dag_seed",
            )

        met: list[str] = []
        unmet: list[str] = []
        for p in direct_prereqs:
            acc = learner_topic_accuracy.get(p)
            if acc is not None and acc >= ready_threshold:
                met.append(p)
            else:
                unmet.append(p)

        status: PrereqStatus = "known_ready" if not unmet else "known_blocked"
        return TopicReadiness(
            topic_id=topic_id,
            status=status,
            unmet_prerequisites=tuple(unmet),
            met_prerequisites=tuple(met),
            prereq_graph_coverage="lab_dag_seed",
        )

    def summary_stats(self, catalog_400: pd.DataFrame) -> dict[str, object]:
        """Return structural DAG metrics and curriculum-order discrepancy audit."""
        roots = sorted(n for n in self.lab_nodes if len(self.rev_adj[n]) == 0)
        leaves = sorted(n for n in self.lab_nodes if len(self.adj[n]) == 0)
        isolated = sorted(n for n in self.lab_nodes if len(self.rev_adj[n]) == 0 and len(self.adj[n]) == 0)

        cat_map = catalog_400.set_index("topic_id")[["track", "relative_order"]].to_dict("index")
        backward_edges: list[dict[str, object]] = []
        cross_track_edges: list[dict[str, object]] = []
        for u in sorted(self.lab_nodes):
            for v in self.adj[u]:
                if cat_map[u]["track"] == cat_map[v]["track"] and cat_map[u]["relative_order"] > cat_map[v]["relative_order"]:
                    backward_edges.append(
                        {
                            "prerequisite": u,
                            "prereq_order": int(cat_map[u]["relative_order"]),
                            "dependent": v,
                            "dep_order": int(cat_map[v]["relative_order"]),
                        }
                    )
                if cat_map[u]["track"] != cat_map[v]["track"]:
                    cross_track_edges.append(
                        {
                            "prerequisite": u,
                            "prereq_track": str(cat_map[u]["track"]),
                            "dependent": v,
                            "dep_track": str(cat_map[v]["track"]),
                        }
                    )

        depth_hist: dict[int, int] = defaultdict(int)
        for d in self._depths.values():
            depth_hist[d] += 1

        return {
            "num_lab_nodes": len(self.lab_nodes),
            "num_edges": sum(len(v) for v in self.adj.values()),
            "num_roots": len(roots),
            "roots": roots,
            "num_leaves": len(leaves),
            "num_isolated_lab_nodes": len(isolated),
            "max_depth": max(self._depths.values()) if self._depths else 0,
            "depth_distribution": dict(sorted(depth_hist.items())),
            "backward_vs_relative_order_edges": backward_edges,
            "cross_track_edges_count": len(cross_track_edges),
            "unmodeled_catalog_topics_count": int(len(catalog_400) - len(self.lab_nodes)),
        }
