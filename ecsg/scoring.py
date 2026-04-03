from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from ecsg.clustering import RuleBasedSubquestionSplitter
from ecsg.schema import ClusterState, EvidenceCluster
from retrieval.lexical import simple_tokenize


_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "at", "by", "with",
    "is", "was", "were", "are", "be", "been", "being",
    "and", "or", "if", "then", "than", "that", "which", "who", "whose",
    "what", "when", "where", "how", "did", "do", "does",
    "from", "as", "it", "its", "their", "his", "her",
}


@dataclass
class ClusterScoringConfig:
    """
    分数加权配置。后面你可以直接做 ablation。
    """
    alpha_relevance: float = 0.25
    alpha_coverage: float = 0.20
    alpha_novelty: float = 0.15
    alpha_bridge: float = 0.15
    alpha_conflict_penalty: float = 0.05
    alpha_redundancy_penalty: float = 0.10
    alpha_drift_penalty: float = 0.10


class ClusterScorer:
    """
    第一版规则式 cluster scorer。
    输入 clusters，输出每个 cluster 的 state 和 role。
    """

    def __init__(self, config: ClusterScoringConfig | None = None):
        self.config = config or ClusterScoringConfig()
        self.subq_splitter = RuleBasedSubquestionSplitter()

    def score_clusters(
        self,
        question: str,
        clusters: list[EvidenceCluster],
        selected_backbone: list[EvidenceCluster] | None = None,
    ) -> list[EvidenceCluster]:
        """
        对所有 clusters 打分并写回 cluster.state / cluster.role。
        """
        selected_backbone = selected_backbone or []

        question_tokens = self._content_tokens(question)
        question_entities = self._candidate_entities(question)
        subquestions = self.subq_splitter.split(question)

        for cluster in clusters:
            cluster_tokens = self._content_tokens(cluster.summary or self._cluster_text(cluster))
            cluster_full_tokens = self._content_tokens(self._cluster_text(cluster))

            relevance = self._overlap_ratio(question_tokens, cluster_tokens)
            coverage = self._coverage_score(question_entities, subquestions, cluster)
            novelty = self._novelty_score(cluster, selected_backbone)
            redundancy = self._redundancy_score(cluster, selected_backbone)
            drift = self._drift_score(question_tokens, cluster_full_tokens)
            bridge = self._bridge_utility(question, question_entities, cluster)
            conflict = self._conflict_score(cluster)

            backbone_contrib = (
                self.config.alpha_relevance * relevance
                + self.config.alpha_coverage * coverage
                + self.config.alpha_novelty * novelty
                + self.config.alpha_bridge * bridge
                - self.config.alpha_conflict_penalty * conflict
                - self.config.alpha_redundancy_penalty * redundancy
                - self.config.alpha_drift_penalty * drift
            )
            backbone_contrib = self._clip01(backbone_contrib)

            cluster.state = ClusterState(
                relevance=relevance,
                coverage=coverage,
                novelty=novelty,
                redundancy=redundancy,
                drift=drift,
                bridge_utility=bridge,
                conflict_score=conflict,
                backbone_contrib=backbone_contrib,
            )

            cluster.role = self._infer_role(question, question_entities, cluster)
            cluster.linked_subquestions = self._link_subquestions(subquestions, cluster)
            cluster.risk_note = self._risk_note(cluster)

        return clusters

    def rank_clusters_for_backbone(
        self,
        clusters: list[EvidenceCluster],
        topk: int = 3,
    ) -> list[EvidenceCluster]:
        ranked = sorted(
            clusters,
            key=lambda c: c.state.backbone_contrib,
            reverse=True,
        )
        return ranked[:topk]

    def detect_gap_slots(
        self,
        question: str,
        backbone_clusters: list[EvidenceCluster],
    ) -> list[str]:
        """
        第一版 gap slot:
        看 question 中的实体或关键信号是否在 backbone 里缺失。
        """
        question_entities = self._candidate_entities(question)
        covered_tokens: set[str] = set()

        for cluster in backbone_clusters:
            covered_tokens |= set(self._content_tokens(self._cluster_text(cluster)))

        gaps: list[str] = []
        for ent in question_entities:
            ent_toks = set(self._content_tokens(ent))
            if ent_toks and not ent_toks.issubset(covered_tokens):
                gaps.append(f"missing_entity::{ent}")

        if len(backbone_clusters) < 2:
            gaps.append("missing_bridge::insufficient_backbone")

        return gaps

    def _cluster_text(self, cluster: EvidenceCluster) -> str:
        return " ".join(p.text for p in cluster.passages if p.text)

    def _coverage_score(
        self,
        question_entities: list[str],
        subquestions: list[str],
        cluster: EvidenceCluster,
    ) -> float:
        text = self._cluster_text(cluster).lower()

        ent_hits = 0
        for ent in question_entities:
            if ent.lower() in text:
                ent_hits += 1
        ent_score = ent_hits / max(len(question_entities), 1)

        subq_hits = 0
        for subq in subquestions:
            toks = set(self._content_tokens(subq))
            if toks and len(toks & set(self._content_tokens(text))) >= max(1, len(toks) // 3):
                subq_hits += 1
        subq_score = subq_hits / max(len(subquestions), 1)

        return self._clip01(0.6 * ent_score + 0.4 * subq_score)

    def _novelty_score(
        self,
        cluster: EvidenceCluster,
        selected_backbone: list[EvidenceCluster],
    ) -> float:
        if not selected_backbone:
            return 1.0

        cur = set(self._content_tokens(self._cluster_text(cluster)))
        if not cur:
            return 0.0

        max_overlap = 0.0
        for b in selected_backbone:
            bt = set(self._content_tokens(self._cluster_text(b)))
            overlap = len(cur & bt) / max(len(cur | bt), 1)
            max_overlap = max(max_overlap, overlap)

        return self._clip01(1.0 - max_overlap)

    def _redundancy_score(
        self,
        cluster: EvidenceCluster,
        selected_backbone: list[EvidenceCluster],
    ) -> float:
        if not selected_backbone:
            return 0.0

        cur = set(self._content_tokens(self._cluster_text(cluster)))
        if not cur:
            return 0.0

        max_overlap = 0.0
        for b in selected_backbone:
            bt = set(self._content_tokens(self._cluster_text(b)))
            overlap = len(cur & bt) / max(len(cur | bt), 1)
            max_overlap = max(max_overlap, overlap)

        return self._clip01(max_overlap)

    def _drift_score(
        self,
        question_tokens: list[str],
        cluster_tokens: list[str],
    ) -> float:
        """
        drift 越高表示越偏离问题主线。
        """
        qset = set(question_tokens)
        cset = set(cluster_tokens)
        if not cset:
            return 1.0

        overlap = len(qset & cset) / max(len(qset), 1)
        return self._clip01(1.0 - overlap)

    def _bridge_utility(
        self,
        question: str,
        question_entities: list[str],
        cluster: EvidenceCluster,
    ) -> float:
        """
        非严格桥接估计：
        - 同时包含多个 question 实体
        - 或 title 本身提供连接信息
        """
        text = (cluster.metadata.get("title", "") + " " + self._cluster_text(cluster)).lower()

        hits = 0
        for ent in question_entities:
            if ent.lower() in text:
                hits += 1

        entity_pair_signal = 1.0 if hits >= 2 else 0.0

        bridge_keywords = {
            "born", "directed", "written", "located", "capital", "member",
            "played", "founded", "married", "part of", "won", "president",
            "author", "city", "country", "album", "film",
        }
        kw_hits = sum(1 for kw in bridge_keywords if kw in text)
        kw_score = min(1.0, kw_hits / 3.0)

        return self._clip01(0.7 * entity_pair_signal + 0.3 * kw_score)

    def _conflict_score(self, cluster: EvidenceCluster) -> float:
        """
        第一版非常保守：
        如果出现大量不确定或冲突词，记一点 conflict。
        """
        text = self._cluster_text(cluster).lower()
        conflict_markers = [
            "however", "but", "although", "instead", "not", "disputed",
            "controversy", "contrary", "unclear", "unknown",
        ]
        hits = sum(1 for m in conflict_markers if m in text)
        return self._clip01(hits / 4.0)

    def _infer_role(
        self,
        question: str,
        question_entities: list[str],
        cluster: EvidenceCluster,
    ) -> str:
        text = self._cluster_text(cluster).lower()
        title = str(cluster.metadata.get("title", "")).lower()

        ent_hits = sum(1 for ent in question_entities if ent.lower() in text or ent.lower() in title)

        if cluster.state.conflict_score > 0.5:
            return "conflict"

        if cluster.state.bridge_utility > 0.6 and ent_hits >= 2:
            return "bridge"

        if ent_hits >= 1 and cluster.state.relevance > 0.2:
            return "entity"

        if cluster.state.relevance < 0.1 and cluster.state.drift > 0.8:
            return "distractor"

        if "if" in question.lower() or "compare" in question.lower():
            return "constraint"

        return "background"

    def _link_subquestions(self, subquestions: list[str], cluster: EvidenceCluster) -> list[str]:
        text_tokens = set(self._content_tokens(self._cluster_text(cluster)))
        linked: list[str] = []

        for subq in subquestions:
            sq_tokens = set(self._content_tokens(subq))
            if not sq_tokens:
                continue
            overlap = len(text_tokens & sq_tokens) / max(len(sq_tokens), 1)
            if overlap >= 0.3:
                linked.append(subq)

        return linked

    def _risk_note(self, cluster: EvidenceCluster) -> str:
        notes: list[str] = []

        if cluster.state.drift > 0.7:
            notes.append("possible_topic_drift")
        if cluster.state.redundancy > 0.7:
            notes.append("high_redundancy")
        if cluster.state.conflict_score > 0.5:
            notes.append("possible_conflict")

        return ",".join(notes)

    def _content_tokens(self, text: str) -> list[str]:
        toks = simple_tokenize(text)
        return [t for t in toks if t not in _STOPWORDS and len(t) > 1]

    def _candidate_entities(self, question: str) -> list[str]:
        """
        第一版不做 NER，用启发式:
        - 提取首字母大写片段
        - 再补一点长 token 线索
        """
        raw_tokens = question.replace("?", " ").split()
        spans: list[str] = []
        current: list[str] = []

        for tok in raw_tokens:
            clean = tok.strip(",.()[]{}")
            if not clean:
                continue

            if clean[:1].isupper():
                current.append(clean)
            else:
                if current:
                    spans.append(" ".join(current))
                    current = []

        if current:
            spans.append(" ".join(current))

        if spans:
            return spans[:5]

        # 没识别到实体时退回高信息词
        toks = self._content_tokens(question)
        return toks[:5]

    @staticmethod
    def _overlap_ratio(a: list[str], b: list[str]) -> float:
        aset = set(a)
        bset = set(b)
        if not aset:
            return 0.0
        return min(1.0, len(aset & bset) / len(aset))

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, x))
