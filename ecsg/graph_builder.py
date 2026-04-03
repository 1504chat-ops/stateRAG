from __future__ import annotations

from dataclasses import dataclass

from ecsg.scoring import ClusterScorer
from ecsg.schema import ECSG, Edge, EvidenceCluster
from retrieval.lexical import simple_tokenize


@dataclass
class GraphBuildConfig:
    """
    图构建阶段的阈值配置。
    """
    support_threshold: float = 0.45
    bridge_threshold: float = 0.55
    redundancy_threshold: float = 0.60
    conflict_threshold: float = 0.60
    backbone_topk: int = 3


class ECSGBuilder:
    """
    第一版 ECSG builder:
    1. 对 clusters 打分
    2. 选择 backbone
    3. 构建 edges
    4. 检测 gap slots
    """

    def __init__(
        self,
        scorer: ClusterScorer | None = None,
        config: GraphBuildConfig | None = None,
    ):
        self.scorer = scorer or ClusterScorer()
        self.config = config or GraphBuildConfig()

    def build(
        self,
        question: str,
        clusters: list[EvidenceCluster],
    ) -> ECSG:
        # 先做第一轮基础打分
        clusters = self.scorer.score_clusters(
            question=question,
            clusters=clusters,
            selected_backbone=[],
        )

        # 选 backbone
        backbone_clusters = self.scorer.rank_clusters_for_backbone(
            clusters=clusters,
            topk=min(self.config.backbone_topk, len(clusters)),
        )
        backbone_ids = [c.cid for c in backbone_clusters]

        # 再基于 backbone 重算一次 novelty / redundancy 等
        clusters = self.scorer.score_clusters(
            question=question,
            clusters=clusters,
            selected_backbone=backbone_clusters,
        )

        ecsg = ECSG(question=question)

        for cluster in clusters:
            ecsg.add_cluster(cluster)

        edges = self._build_edges(clusters)
        for edge in edges:
            ecsg.add_edge(edge)

        ecsg.backbone = [c.cid for c in sorted(
            clusters,
            key=lambda c: c.state.backbone_contrib,
            reverse=True
        )[:min(self.config.backbone_topk, len(clusters))]]

        ecsg.gap_slots = self.scorer.detect_gap_slots(
            question=question,
            backbone_clusters=ecsg.get_backbone_clusters(),
        )

        ecsg.history.append({
            "stage": "initial_build",
            "num_clusters": len(clusters),
            "num_edges": len(edges),
            "backbone": ecsg.backbone,
            "gap_slots": list(ecsg.gap_slots),
        })

        ecsg.metadata["builder"] = "ECSGBuilder"
        ecsg.metadata["config"] = {
            "support_threshold": self.config.support_threshold,
            "bridge_threshold": self.config.bridge_threshold,
            "redundancy_threshold": self.config.redundancy_threshold,
            "conflict_threshold": self.config.conflict_threshold,
            "backbone_topk": self.config.backbone_topk,
        }

        return ecsg

    def _build_edges(self, clusters: list[EvidenceCluster]) -> list[Edge]:
        edges: list[Edge] = []

        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                c1 = clusters[i]
                c2 = clusters[j]

                overlap = self._token_jaccard(c1, c2)
                title_overlap = 1.0 if c1.title_set & c2.title_set else 0.0
                bridge_signal = self._bridge_signal(c1, c2)
                conflict_signal = self._conflict_signal(c1, c2)

                # redundancy
                if overlap >= self.config.redundancy_threshold:
                    edges.append(
                        Edge(
                            src=c1.cid,
                            dst=c2.cid,
                            edge_type="redundancy",
                            weight=overlap,
                            metadata={"token_jaccard": overlap},
                        )
                    )
                    continue

                # conflict
                if conflict_signal >= self.config.conflict_threshold:
                    edges.append(
                        Edge(
                            src=c1.cid,
                            dst=c2.cid,
                            edge_type="conflict",
                            weight=conflict_signal,
                            metadata={"conflict_signal": conflict_signal},
                        )
                    )
                    continue

                # bridge
                if bridge_signal >= self.config.bridge_threshold:
                    edges.append(
                        Edge(
                            src=c1.cid,
                            dst=c2.cid,
                            edge_type="bridge",
                            weight=bridge_signal,
                            metadata={"bridge_signal": bridge_signal},
                        )
                    )
                    continue

                # support / semantic
                support_score = max(overlap, title_overlap * 0.7)
                if support_score >= self.config.support_threshold:
                    edges.append(
                        Edge(
                            src=c1.cid,
                            dst=c2.cid,
                            edge_type="support",
                            weight=support_score,
                            metadata={
                                "token_jaccard": overlap,
                                "title_overlap": title_overlap,
                            },
                        )
                    )
                elif overlap > 0.15:
                    edges.append(
                        Edge(
                            src=c1.cid,
                            dst=c2.cid,
                            edge_type="semantic",
                            weight=overlap,
                            metadata={"token_jaccard": overlap},
                        )
                    )

        return edges

    def _token_jaccard(self, c1: EvidenceCluster, c2: EvidenceCluster) -> float:
        t1 = set(self._cluster_tokens(c1))
        t2 = set(self._cluster_tokens(c2))
        if not t1 or not t2:
            return 0.0
        return len(t1 & t2) / max(len(t1 | t2), 1)

    def _bridge_signal(self, c1: EvidenceCluster, c2: EvidenceCluster) -> float:
        """
        两个 cluster 是否形成桥接关系的简单估计：
        - 一方像 entity，一方像 bridge
        - 或两边都覆盖不同问题片段，但词项有中度相交
        """
        role_bonus = 0.0
        roles = {c1.role, c2.role}
        if "bridge" in roles and "entity" in roles:
            role_bonus = 0.6
        elif "bridge" in roles:
            role_bonus = 0.45

        subq_overlap = len(set(c1.linked_subquestions) ^ set(c2.linked_subquestions))
        subq_bonus = min(0.4, subq_overlap * 0.2)

        token_overlap = self._token_jaccard(c1, c2)
        return min(1.0, role_bonus + 0.3 * token_overlap + subq_bonus)

    def _conflict_signal(self, c1: EvidenceCluster, c2: EvidenceCluster) -> float:
        """
        第一版冲突估计：
        - 双方都高 conflict_score
        - 同时有一定主题相似
        """
        topic_overlap = self._token_jaccard(c1, c2)
        if topic_overlap < 0.15:
            return 0.0

        avg_conf = (c1.state.conflict_score + c2.state.conflict_score) / 2.0
        return min(1.0, 0.7 * avg_conf + 0.3 * topic_overlap)

    def _cluster_tokens(self, cluster: EvidenceCluster) -> list[str]:
        text = " ".join([cluster.summary] + [p.text for p in cluster.passages])
        toks = simple_tokenize(text)
        return [t for t in toks if len(t) > 1]
