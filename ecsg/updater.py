from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from data.twowiki import Passage
from ecsg.clustering import TitleBasedClusterer
from ecsg.graph_builder import ECSGBuilder
from ecsg.schema import ECSG, EvidenceCluster


@dataclass
class ECSGUpdateConfig:
    """
    ECSG 更新阶段的控制参数。
    """
    attach_same_title: bool = True
    attach_summary_overlap_threshold: float = 0.35
    spawn_when_unmatched: bool = True
    merge_after_update: bool = True
    merge_threshold: float = 0.75
    rebuild_graph_after_update: bool = True
    backbone_topk: int = 3


class ECSGUpdater:
    """
    第一版 ECSG 更新器。
    支持三类基础操作：
    - attach: 新 passage 挂到已有 cluster
    - spawn: 新建 cluster
    - merge: 更新后合并高度重叠的 cluster

    当前策略尽量简单、可解释，便于调试。
    """

    def __init__(
        self,
        builder: ECSGBuilder | None = None,
        config: ECSGUpdateConfig | None = None,
    ):
        self.builder = builder or ECSGBuilder()
        self.config = config or ECSGUpdateConfig()
        self._title_clusterer = TitleBasedClusterer()

    def update_with_passages(
        self,
        ecsg: ECSG,
        new_passages: Iterable[Passage],
    ) -> ECSG:
        """
        输入已有 ECSG 和新增 passages，返回更新后的 ECSG。
        """
        new_passages = list(new_passages)
        if not new_passages:
            ecsg.history.append({
                "stage": "update",
                "operation": "no_new_passages",
                "num_new_passages": 0,
            })
            return ecsg

        attach_count = 0
        spawn_count = 0

        for passage in new_passages:
            matched_cluster = self._find_best_attach_cluster(ecsg, passage)

            if matched_cluster is not None:
                self._attach_passage_to_cluster(matched_cluster, passage)
                attach_count += 1
            elif self.config.spawn_when_unmatched:
                new_cluster = self._spawn_cluster(ecsg.question, passage, index=len(ecsg.clusters))
                ecsg.add_cluster(new_cluster)
                spawn_count += 1

        merged_count = 0
        if self.config.merge_after_update:
            merged_count = self._merge_similar_clusters(ecsg)

        if self.config.rebuild_graph_after_update:
            ecsg = self._rebuild_ecsg(ecsg)

        ecsg.history.append({
            "stage": "update",
            "operation": "update_with_passages",
            "num_new_passages": len(new_passages),
            "attach_count": attach_count,
            "spawn_count": spawn_count,
            "merged_count": merged_count,
            "num_clusters_after": len(ecsg.clusters),
            "num_edges_after": len(ecsg.edges),
            "backbone_after": list(ecsg.backbone),
            "gap_slots_after": list(ecsg.gap_slots),
        })

        return ecsg

    def update_with_clusters(
        self,
        ecsg: ECSG,
        new_clusters: Iterable[EvidenceCluster],
    ) -> ECSG:
        """
        如果外部已经完成 passage->cluster 聚类，可以直接传 cluster 进来。
        """
        new_clusters = list(new_clusters)
        if not new_clusters:
            ecsg.history.append({
                "stage": "update",
                "operation": "no_new_clusters",
                "num_new_clusters": 0,
            })
            return ecsg

        for cluster in new_clusters:
            matched = self._find_best_merge_target(ecsg, cluster)
            if matched is not None:
                self._merge_two_clusters(matched, cluster)
            else:
                ecsg.add_cluster(cluster)

        if self.config.merge_after_update:
            self._merge_similar_clusters(ecsg)

        if self.config.rebuild_graph_after_update:
            ecsg = self._rebuild_ecsg(ecsg)

        ecsg.history.append({
            "stage": "update",
            "operation": "update_with_clusters",
            "num_new_clusters": len(new_clusters),
            "num_clusters_after": len(ecsg.clusters),
            "num_edges_after": len(ecsg.edges),
            "backbone_after": list(ecsg.backbone),
            "gap_slots_after": list(ecsg.gap_slots),
        })

        return ecsg

    def _find_best_attach_cluster(
        self,
        ecsg: ECSG,
        passage: Passage,
    ) -> EvidenceCluster | None:
        """
        为一个新 passage 找最合适的已有 cluster。
        优先级：
        1. title 完全相同
        2. passage 与 cluster summary / text 有足够重叠
        """
        if not ecsg.clusters:
            return None

        # 1) same title attach
        if self.config.attach_same_title:
            same_title = [
                c for c in ecsg.clusters.values()
                if any(p.title == passage.title for p in c.passages)
            ]
            if same_title:
                # 优先选 backbone_contrib 更高的
                same_title = sorted(
                    same_title,
                    key=lambda c: c.state.backbone_contrib,
                    reverse=True,
                )
                return same_title[0]

        # 2) overlap-based attach
        best_cluster = None
        best_score = 0.0
        for cluster in ecsg.clusters.values():
            score = self._passage_cluster_overlap(passage, cluster)
            if score > best_score:
                best_score = score
                best_cluster = cluster

        if best_score >= self.config.attach_summary_overlap_threshold:
            return best_cluster

        return None

    def _attach_passage_to_cluster(
        self,
        cluster: EvidenceCluster,
        passage: Passage,
    ) -> None:
        """
        将 passage 挂到已有 cluster，避免重复 pid。
        """
        if any(p.pid == passage.pid for p in cluster.passages):
            return

        cluster.passages.append(passage)
        cluster.passages = sorted(cluster.passages, key=lambda x: (x.title, x.sent_id))
        cluster.summary = self._rebuild_cluster_summary(cluster)
        cluster.metadata["num_passages"] = len(cluster.passages)

    def _spawn_cluster(
        self,
        question: str,
        passage: Passage,
        index: int,
    ) -> EvidenceCluster:
        """
        单 passage 生成一个新 cluster。
        """
        cid = f"cluster::spawn::{self._normalize_title(passage.title)}::{index}"
        return EvidenceCluster(
            cid=cid,
            question=question,
            passages=[passage],
            summary=passage.text.strip(),
            metadata={
                "cluster_method": "spawn_from_update",
                "title": passage.title,
                "num_passages": 1,
            },
        )

    def _merge_similar_clusters(self, ecsg: ECSG) -> int:
        """
        合并高度重叠的 cluster。
        这是第一版 merge，使用贪心策略。
        """
        cids = list(ecsg.clusters.keys())
        removed: set[str] = set()
        merged_count = 0

        for i in range(len(cids)):
            if cids[i] in removed or cids[i] not in ecsg.clusters:
                continue
            c1 = ecsg.clusters[cids[i]]

            for j in range(i + 1, len(cids)):
                if cids[j] in removed or cids[j] not in ecsg.clusters:
                    continue
                c2 = ecsg.clusters[cids[j]]

                score = self._cluster_merge_score(c1, c2)
                if score >= self.config.merge_threshold:
                    # 保留 passage 更多 / backbone 更强的 cluster
                    keep, drop = self._choose_merge_direction(c1, c2)
                    self._merge_two_clusters(keep, drop)
                    removed.add(drop.cid)
                    if drop.cid in ecsg.clusters:
                        del ecsg.clusters[drop.cid]
                    merged_count += 1

        return merged_count

    def _merge_two_clusters(
        self,
        keep: EvidenceCluster,
        incoming: EvidenceCluster,
    ) -> None:
        """
        将 incoming 合并进 keep。
        """
        existing = {p.pid for p in keep.passages}
        for p in incoming.passages:
            if p.pid not in existing:
                keep.passages.append(p)

        keep.passages = sorted(keep.passages, key=lambda x: (x.title, x.sent_id))
        keep.summary = self._rebuild_cluster_summary(keep)
        keep.linked_subquestions = sorted(set(keep.linked_subquestions + incoming.linked_subquestions))
        keep.metadata["num_passages"] = len(keep.passages)
        keep.metadata["merged_from"] = sorted(
            set(keep.metadata.get("merged_from", []) + [incoming.cid])
        )

    def _find_best_merge_target(
        self,
        ecsg: ECSG,
        new_cluster: EvidenceCluster,
    ) -> EvidenceCluster | None:
        if not ecsg.clusters:
            return None

        best_cluster = None
        best_score = 0.0
        for cluster in ecsg.clusters.values():
            score = self._cluster_merge_score(cluster, new_cluster)
            if score > best_score:
                best_score = score
                best_cluster = cluster

        if best_score >= self.config.merge_threshold:
            return best_cluster
        return None

    def _rebuild_ecsg(self, ecsg: ECSG) -> ECSG:
        """
        重新基于当前 clusters 构建 ECSG 的状态分、backbone、edges、gap slots。
        保留 history。
        """
        old_history = list(ecsg.history)
        old_metadata = dict(ecsg.metadata)

        rebuilt = self.builder.build(
            question=ecsg.question,
            clusters=list(ecsg.clusters.values()),
        )
        rebuilt.history = old_history + rebuilt.history
        rebuilt.metadata.update(old_metadata)
        rebuilt.metadata["last_rebuild"] = "after_update"
        return rebuilt

    def _passage_cluster_overlap(
        self,
        passage: Passage,
        cluster: EvidenceCluster,
    ) -> float:
        """
        新 passage 与 cluster 的轻量重叠度。
        """
        p_tokens = set(self._tokens(passage.text + " " + passage.title))
        c_tokens = set(self._tokens(cluster.summary + " " + self._cluster_text(cluster)))

        if not p_tokens or not c_tokens:
            return 0.0

        jaccard = len(p_tokens & c_tokens) / max(len(p_tokens | c_tokens), 1)

        same_title_bonus = 0.2 if any(p.title == passage.title for p in cluster.passages) else 0.0
        return min(1.0, jaccard + same_title_bonus)

    def _cluster_merge_score(
        self,
        c1: EvidenceCluster,
        c2: EvidenceCluster,
    ) -> float:
        """
        cluster 合并分数：
        - title 重合强烈加分
        - token overlap
        - role 一致轻微加分
        """
        t1 = set(self._tokens(self._cluster_text(c1) + " " + c1.summary))
        t2 = set(self._tokens(self._cluster_text(c2) + " " + c2.summary))

        if not t1 or not t2:
            token_overlap = 0.0
        else:
            token_overlap = len(t1 & t2) / max(len(t1 | t2), 1)

        title_overlap = 1.0 if c1.title_set & c2.title_set else 0.0
        role_bonus = 0.1 if c1.role == c2.role and c1.role != "unknown" else 0.0

        return min(1.0, 0.6 * title_overlap + 0.3 * token_overlap + role_bonus)

    def _choose_merge_direction(
        self,
        c1: EvidenceCluster,
        c2: EvidenceCluster,
    ) -> tuple[EvidenceCluster, EvidenceCluster]:
        """
        决定 merge 时保留谁。
        """
        score1 = (len(c1.passages), c1.state.backbone_contrib)
        score2 = (len(c2.passages), c2.state.backbone_contrib)
        if score1 >= score2:
            return c1, c2
        return c2, c1

    def _rebuild_cluster_summary(
        self,
        cluster: EvidenceCluster,
        max_sentences: int = 2,
    ) -> str:
        texts = [p.text.strip() for p in cluster.passages if p.text.strip()]
        return " ".join(texts[:max_sentences])

    def _cluster_text(self, cluster: EvidenceCluster) -> str:
        return " ".join(p.text for p in cluster.passages if p.text)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [t.lower() for t in text.replace(".", " ").replace(",", " ").split() if t.strip()]

    @staticmethod
    def _normalize_title(title: str) -> str:
        return title.lower().replace(" ", "_").replace("/", "_")
