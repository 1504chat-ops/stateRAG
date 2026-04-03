from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from data.twowiki import Passage


@dataclass
class ClusterState:
    """
    ECSG 中单个证据簇的状态向量。
    这些分数是后续 state-driven retrieval 的基础。
    """
    relevance: float = 0.0
    coverage: float = 0.0
    novelty: float = 0.0
    redundancy: float = 0.0
    drift: float = 0.0
    bridge_utility: float = 0.0
    conflict_score: float = 0.0
    backbone_contrib: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "relevance": self.relevance,
            "coverage": self.coverage,
            "novelty": self.novelty,
            "redundancy": self.redundancy,
            "drift": self.drift,
            "bridge_utility": self.bridge_utility,
            "conflict_score": self.conflict_score,
            "backbone_contrib": self.backbone_contrib,
        }


@dataclass
class EvidenceCluster:
    """
    ECSG 的节点对象。
    一个 cluster 对应一组功能相近、语义相近或来源相同的 passages。
    第一版默认按 title 聚类，因此一个 title 一簇。
    """
    cid: str
    question: str
    passages: list[Passage]

    role: str = "unknown"  # entity / bridge / constraint / conflict / background / distractor
    summary: str = ""
    state: ClusterState = field(default_factory=ClusterState)

    linked_subquestions: list[str] = field(default_factory=list)
    risk_note: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def title_set(self) -> set[str]:
        return {p.title for p in self.passages}

    @property
    def passage_ids(self) -> list[str]:
        return [p.pid for p in self.passages]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cid": self.cid,
            "question": self.question,
            "role": self.role,
            "summary": self.summary,
            "state": self.state.to_dict(),
            "linked_subquestions": self.linked_subquestions,
            "risk_note": self.risk_note,
            "metadata": self.metadata,
            "passages": [
                {
                    "pid": p.pid,
                    "title": p.title,
                    "sent_id": p.sent_id,
                    "text": p.text,
                    "metadata": p.metadata,
                }
                for p in self.passages
            ],
        }


@dataclass
class Edge:
    """
    ECSG 中的边。
    edge_type 第一版支持:
    - support
    - bridge
    - redundancy
    - conflict
    - semantic
    """
    src: str
    dst: str
    edge_type: str
    weight: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "edge_type": self.edge_type,
            "weight": self.weight,
            "metadata": self.metadata,
        }


@dataclass
class ECSG:
    """
    Evidence Cluster State Graph.
    这是检索阶段维护的状态图，而不是事实图谱。
    """
    question: str
    clusters: dict[str, EvidenceCluster] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    gap_slots: list[str] = field(default_factory=list)
    backbone: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_cluster(self, cluster: EvidenceCluster) -> None:
        self.clusters[cluster.cid] = cluster

    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)

    def get_cluster(self, cid: str) -> EvidenceCluster:
        return self.clusters[cid]

    def get_backbone_clusters(self) -> list[EvidenceCluster]:
        return [self.clusters[cid] for cid in self.backbone if cid in self.clusters]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "clusters": {cid: c.to_dict() for cid, c in self.clusters.items()},
            "edges": [e.to_dict() for e in self.edges],
            "gap_slots": self.gap_slots,
            "backbone": self.backbone,
            "history": self.history,
            "metadata": self.metadata,
        }
