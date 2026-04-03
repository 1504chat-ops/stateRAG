from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ecsg.schema import ECSG, EvidenceCluster


@dataclass
class ClusterCard:
    """
    EIP 中对单个高价值 cluster 的结构化描述。
    """
    cid: str
    role: str
    summary: str
    supports_subquestions: list[str] = field(default_factory=list)
    confidence: float = 0.0
    linked_clusters: list[str] = field(default_factory=list)
    risk_note: str = ""
    grounding_passages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cid": self.cid,
            "role": self.role,
            "summary": self.summary,
            "supports_subquestions": self.supports_subquestions,
            "confidence": self.confidence,
            "linked_clusters": self.linked_clusters,
            "risk_note": self.risk_note,
            "grounding_passages": self.grounding_passages,
        }


@dataclass
class EIP:
    """
    Evidence Interpretation Pack.
    这是生成阶段消费的结构化证据接口。
    """
    query_frame: dict[str, Any]
    evidence_backbone: list[str]
    cluster_cards: list[ClusterCard]
    reasoning_skeleton: list[str]
    grounding_panel: dict[str, list[dict[str, Any]]]
    answer_policy: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_frame": self.query_frame,
            "evidence_backbone": self.evidence_backbone,
            "cluster_cards": [c.to_dict() for c in self.cluster_cards],
            "reasoning_skeleton": self.reasoning_skeleton,
            "grounding_panel": self.grounding_panel,
            "answer_policy": self.answer_policy,
            "metadata": self.metadata,
        }


@dataclass
class EIPExportConfig:
    """
    EIP 导出配置。
    """
    max_backbone_cards: int = 4
    max_grounding_passages_per_cluster: int = 3
    include_non_backbone_linked_clusters: bool = True
    min_confidence_for_card: float = 0.05


class EIPExporter:
    """
    第一版 EIP 导出器。

    核心职责：
    1. 从收敛后的 ECSG 选出 backbone
    2. 构造 cluster cards
    3. 构造 reasoning skeleton
    4. 提供 grounding panel
    5. 输出 answer policy
    """

    def __init__(self, config: EIPExportConfig | None = None):
        self.config = config or EIPExportConfig()

    def export(self, ecsg: ECSG) -> EIP:
        backbone_clusters = ecsg.get_backbone_clusters()
        backbone_clusters = backbone_clusters[: self.config.max_backbone_cards]

        cluster_cards: list[ClusterCard] = []
        grounding_panel: dict[str, list[dict[str, Any]]] = {}

        selected_cids = {c.cid for c in backbone_clusters}

        if self.config.include_non_backbone_linked_clusters:
            linked_extra = self._collect_linked_clusters(ecsg, selected_cids)
            selected_clusters = backbone_clusters + [
                c for c in linked_extra if c.cid not in selected_cids
            ]
        else:
            selected_clusters = backbone_clusters

        # 去重并按 backbone_contrib 排序
        dedup: dict[str, EvidenceCluster] = {c.cid: c for c in selected_clusters}
        selected_clusters = sorted(
            dedup.values(),
            key=lambda c: c.state.backbone_contrib,
            reverse=True,
        )

        for cluster in selected_clusters:
            confidence = self._cluster_confidence(cluster)
            if confidence < self.config.min_confidence_for_card:
                continue

            linked_clusters = self._linked_cluster_ids(ecsg, cluster.cid)
            grounding = self._build_grounding_passages(cluster)

            card = ClusterCard(
                cid=cluster.cid,
                role=cluster.role,
                summary=cluster.summary,
                supports_subquestions=list(cluster.linked_subquestions),
                confidence=confidence,
                linked_clusters=linked_clusters,
                risk_note=cluster.risk_note,
                grounding_passages=grounding,
            )
            cluster_cards.append(card)
            grounding_panel[cluster.cid] = grounding

        query_frame = self._build_query_frame(ecsg, cluster_cards)
        reasoning_skeleton = self._build_reasoning_skeleton(ecsg, cluster_cards)
        answer_policy = self._build_answer_policy(ecsg, cluster_cards)

        return EIP(
            query_frame=query_frame,
            evidence_backbone=list(ecsg.backbone),
            cluster_cards=cluster_cards,
            reasoning_skeleton=reasoning_skeleton,
            grounding_panel=grounding_panel,
            answer_policy=answer_policy,
            metadata={
                "source": "EIPExporter",
                "num_clusters_in_ecsg": len(ecsg.clusters),
                "num_edges_in_ecsg": len(ecsg.edges),
                "num_cluster_cards": len(cluster_cards),
                "gap_slots": list(ecsg.gap_slots),
            },
        )

    def _build_query_frame(
        self,
        ecsg: ECSG,
        cluster_cards: list[ClusterCard],
    ) -> dict[str, Any]:
        task_type = self._infer_task_type(ecsg.question)
        all_subquestions = []
        for card in cluster_cards:
            all_subquestions.extend(card.supports_subquestions)

        all_subquestions = list(dict.fromkeys(all_subquestions))

        return {
            "question": ecsg.question,
            "task_type": task_type,
            "subquestions": all_subquestions if all_subquestions else [ecsg.question],
            "constraints": self._infer_constraints(ecsg.question),
            "uncertainty": self._infer_uncertainty(ecsg, cluster_cards),
            "remaining_gaps": list(ecsg.gap_slots),
        }

    def _build_reasoning_skeleton(
        self,
        ecsg: ECSG,
        cluster_cards: list[ClusterCard],
    ) -> list[str]:
        """
        第一版 reasoning skeleton:
        按 role 和 backbone 顺序组织。
        """
        steps: list[str] = []

        if not cluster_cards:
            return [
                "inspect available evidence",
                "identify most relevant supporting passage",
                "produce conservative answer",
            ]

        # backbone 优先
        backbone_cards = [c for c in cluster_cards if c.cid in ecsg.backbone]
        non_backbone_cards = [c for c in cluster_cards if c.cid not in ecsg.backbone]

        if backbone_cards:
            steps.append("identify core evidence backbone")

        for card in backbone_cards:
            if card.role == "entity":
                steps.append(f"use {card.cid} to identify or verify key entity facts")
            elif card.role == "bridge":
                steps.append(f"use {card.cid} to connect entities or subquestions")
            elif card.role == "constraint":
                steps.append(f"use {card.cid} to apply comparison or constraint logic")
            elif card.role == "conflict":
                steps.append(f"use {card.cid} to resolve conflicting evidence carefully")
            else:
                steps.append(f"use {card.cid} as supporting context")

        for card in non_backbone_cards[:2]:
            steps.append(f"cross-check with linked evidence from {card.cid}")

        steps.append("compose final answer from backbone-supported evidence only")
        steps.append("extract supporting facts directly from grounding passages")
        steps.append("derive compact evidence tuples conservatively")

        return steps

    def _build_answer_policy(
        self,
        ecsg: ECSG,
        cluster_cards: list[ClusterCard],
    ) -> dict[str, Any]:
        has_conflict = any(c.role == "conflict" for c in cluster_cards)
        has_gap = len(ecsg.gap_slots) > 0

        return {
            "must_use_backbone_first": True,
            "must_ground_supporting_facts": True,
            "avoid_unsupported_inference": True,
            "prefer_high_confidence_cards": True,
            "conflict_resolution_required": has_conflict,
            "allow_partial_answer_if_insufficient": has_gap,
            "supporting_fact_format": "[title, sent_id]",
            "evidence_format": "[head, relation, tail]",
        }

    def _build_grounding_passages(
        self,
        cluster: EvidenceCluster,
    ) -> list[dict[str, Any]]:
        passages = sorted(cluster.passages, key=lambda p: (p.title, p.sent_id))
        grounding: list[dict[str, Any]] = []

        for p in passages[: self.config.max_grounding_passages_per_cluster]:
            grounding.append(
                {
                    "pid": p.pid,
                    "title": p.title,
                    "sent_id": p.sent_id,
                    "text": p.text,
                }
            )
        return grounding

    def _linked_cluster_ids(self, ecsg: ECSG, cid: str) -> list[str]:
        linked: list[str] = []
        for edge in ecsg.edges:
            if edge.src == cid:
                linked.append(edge.dst)
            elif edge.dst == cid:
                linked.append(edge.src)
        return list(dict.fromkeys(linked))

    def _collect_linked_clusters(
        self,
        ecsg: ECSG,
        selected_cids: set[str],
    ) -> list[EvidenceCluster]:
        linked_clusters: list[EvidenceCluster] = []
        for edge in ecsg.edges:
            if edge.src in selected_cids and edge.dst in ecsg.clusters:
                linked_clusters.append(ecsg.clusters[edge.dst])
            if edge.dst in selected_cids and edge.src in ecsg.clusters:
                linked_clusters.append(ecsg.clusters[edge.src])
        return linked_clusters

    def _cluster_confidence(self, cluster: EvidenceCluster) -> float:
        """
        第一版 cluster confidence:
        综合 backbone_contrib / relevance / coverage / 低 drift
        """
        conf = (
            0.40 * cluster.state.backbone_contrib
            + 0.25 * cluster.state.relevance
            + 0.20 * cluster.state.coverage
            + 0.15 * (1.0 - cluster.state.drift)
        )
        return max(0.0, min(1.0, conf))

    def _infer_task_type(self, question: str) -> str:
        q = question.lower()
        if "compare" in q or "more" in q or "less" in q or "older" in q or "younger" in q:
            return "comparison"
        if "who" in q and ("after" in q or "before" in q):
            return "bridge_temporal"
        if "which" in q or "what" in q:
            return "bridge_lookup"
        if "where" in q:
            return "bridge_location"
        if "when" in q:
            return "bridge_temporal"
        return "multihop_qa"

    def _infer_constraints(self, question: str) -> list[str]:
        q = question.lower()
        constraints: list[str] = []

        keywords = [
            "before", "after", "older", "younger", "more", "less",
            "first", "last", "same", "different", "compare",
        ]
        for kw in keywords:
            if kw in q:
                constraints.append(kw)

        return constraints

    def _infer_uncertainty(
        self,
        ecsg: ECSG,
        cluster_cards: list[ClusterCard],
    ) -> dict[str, Any]:
        avg_conf = 0.0
        if cluster_cards:
            avg_conf = sum(c.confidence for c in cluster_cards) / len(cluster_cards)

        return {
            "has_remaining_gaps": len(ecsg.gap_slots) > 0,
            "avg_cluster_confidence": round(avg_conf, 4),
            "has_conflict_cluster": any(c.role == "conflict" for c in cluster_cards),
        }
