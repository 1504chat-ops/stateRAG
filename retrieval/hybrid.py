from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from data.twowiki import Passage
from retrieval.dense import DenseRetriever
from retrieval.lexical import LexicalRetriever, RetrievalResult


class HybridRetriever:
    """
    混合检索器：
    - lexical recall
    - dense recall
    - score fusion
    - 去重

    第一版用最简单的 min-max 归一化 + 加权求和。
    后续可换成:
    - Reciprocal Rank Fusion
    - lexical first + dense rerank
    - dense recall + lexical filter
    """

    def __init__(
        self,
        lexical_retriever: LexicalRetriever | None = None,
        dense_retriever: DenseRetriever | None = None,
        lexical_weight: float = 0.5,
        dense_weight: float = 0.5,
    ):
        self.lexical = lexical_retriever or LexicalRetriever()
        self.dense = dense_retriever or DenseRetriever()
        self.lexical_weight = lexical_weight
        self.dense_weight = dense_weight
        self.passages: list[Passage] = []

    def index(self, passages: Iterable[Passage]) -> None:
        self.passages = list(passages)
        self.lexical.index(self.passages)
        self.dense.index(self.passages)

    def search(
        self,
        query: str,
        topk: int = 5,
        lexical_topk: int | None = None,
        dense_topk: int | None = None,
    ) -> list[RetrievalResult]:
        if not self.passages:
            raise ValueError("HybridRetriever has not been indexed. Call index(passages) first.")

        lexical_topk = lexical_topk or max(topk * 2, 10)
        dense_topk = dense_topk or max(topk * 2, 10)

        lex_results = self.lexical.search(query, topk=lexical_topk)
        dense_results = self.dense.search(query, topk=dense_topk)

        fused = self._fuse_results(lex_results, dense_results)
        fused.sort(key=lambda x: x.score, reverse=True)
        return fused[:topk]

    def search_mode(
        self,
        query: str,
        mode: str = "hybrid",
        topk: int = 5,
    ) -> list[RetrievalResult]:
        """
        便于做 ablation:
        - lexical
        - dense
        - hybrid
        """
        if mode == "lexical":
            return self.lexical.search(query, topk=topk)
        if mode == "dense":
            return self.dense.search(query, topk=topk)
        if mode == "hybrid":
            return self.search(query, topk=topk)

        raise ValueError(f"Unsupported mode: {mode}")

    def _fuse_results(
        self,
        lex_results: list[RetrievalResult],
        dense_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        lex_scores = {r.passage.pid: r.score for r in lex_results}
        dense_scores = {r.passage.pid: r.score for r in dense_results}

        all_pids = set(lex_scores) | set(dense_scores)
        lex_norm = self._minmax_normalize(lex_scores)
        dense_norm = self._minmax_normalize(dense_scores)

        pid_to_passage = {}
        for r in lex_results:
            pid_to_passage[r.passage.pid] = r.passage
        for r in dense_results:
            pid_to_passage[r.passage.pid] = r.passage

        fused_results: list[RetrievalResult] = []
        for pid in all_pids:
            score = (
                self.lexical_weight * lex_norm.get(pid, 0.0)
                + self.dense_weight * dense_norm.get(pid, 0.0)
            )
            fused_results.append(
                RetrievalResult(
                    passage=pid_to_passage[pid],
                    score=score,
                    source="hybrid",
                )
            )

        return fused_results

    @staticmethod
    def _minmax_normalize(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}

        values = list(scores.values())
        vmin = min(values)
        vmax = max(values)

        if vmax - vmin < 1e-12:
            return {k: 1.0 for k in scores}

        return {
            k: (v - vmin) / (vmax - vmin)
            for k, v in scores.items()
        }
