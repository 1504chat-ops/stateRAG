from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from data.twowiki import Passage
from ecsg.schema import EvidenceCluster


@dataclass
class ClusterBuildResult:
    """
    聚类结果封装，便于后面调试和扩展。
    """
    question: str
    clusters: list[EvidenceCluster]

    def as_dict(self) -> dict[str, EvidenceCluster]:
        return {c.cid: c for c in self.clusters}


class TitleBasedClusterer:
    """
    第一版最小聚类器：
    按 title 聚类。
    适合 2Wiki 的 oracle-context 场景，也最容易调试。
    """

    def cluster(self, question: str, passages: Iterable[Passage]) -> ClusterBuildResult:
        grouped: dict[str, list[Passage]] = defaultdict(list)

        for p in passages:
            grouped[p.title].append(p)

        clusters: list[EvidenceCluster] = []
        for idx, (title, ps) in enumerate(grouped.items()):
            ps = sorted(ps, key=lambda x: x.sent_id)
            cid = f"cluster::{self._normalize_title(title)}::{idx}"
            summary = self._build_summary(ps)

            cluster = EvidenceCluster(
                cid=cid,
                question=question,
                passages=ps,
                summary=summary,
                metadata={
                    "cluster_method": "title",
                    "title": title,
                    "num_passages": len(ps),
                },
            )
            clusters.append(cluster)

        return ClusterBuildResult(question=question, clusters=clusters)

    @staticmethod
    def _build_summary(passages: list[Passage], max_sentences: int = 2) -> str:
        """
        第一版 summary 非生成式，直接取前若干句拼接。
        """
        texts = [p.text.strip() for p in passages if p.text.strip()]
        return " ".join(texts[:max_sentences])

    @staticmethod
    def _normalize_title(title: str) -> str:
        return title.lower().replace(" ", "_").replace("/", "_")


class RuleBasedSubquestionSplitter:
    """
    可选的轻量子问题拆分器。
    第一版很粗糙，但足够给 scoring 和 graph_builder 提供一点结构信号。
    """

    def split(self, question: str) -> list[str]:
        q = question.strip()

        # 尝试按常见多跳问法拆
        separators = [
            " and ",
            " then ",
            " after ",
            " before ",
            " who ",
            " whose ",
            " which ",
            " where ",
            " when ",
        ]

        lowered = q.lower()
        for sep in separators:
            if sep in lowered:
                parts = q.split(sep.strip())
                parts = [p.strip(" ?.") for p in parts if p.strip(" ?.")]
                if len(parts) >= 2:
                    return parts[:3]

        return [q]


def cluster_passages_by_title(question: str, passages: Iterable[Passage]) -> list[EvidenceCluster]:
    """
    函数式接口，方便直接调用。
    """
    clusterer = TitleBasedClusterer()
    result = clusterer.cluster(question=question, passages=passages)
    return result.clusters
