from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from data.twowiki import Passage
from retrieval.lexical import RetrievalResult, simple_tokenize


class SimpleHashingEncoder:
    """
    一个完全无外部依赖的最小文本编码器。
    不是高质量语义模型，但足够让 dense retriever 的接口先跑起来。

    思路：
    - tokenize
    - hash 到固定维度
    - bag-of-words 累加
    - L2 normalize
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = simple_tokenize(text)

        for tok in tokens:
            idx = hash(tok) % self.dim
            vec[idx] += 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class DenseRetriever:
    """
    第一版最小可运行 dense retriever。
    当前默认使用 SimpleHashingEncoder，后续可替换为:
    - SentenceTransformer
    - BGE
    - E5
    - Contriever
    - DPR
    """

    def __init__(self, encoder: SimpleHashingEncoder | None = None):
        self.encoder = encoder or SimpleHashingEncoder(dim=256)
        self.passages: list[Passage] = []
        self.passage_vectors: dict[str, list[float]] = {}
        self._pid_to_passage: dict[str, Passage] = {}

    def index(self, passages: Iterable[Passage]) -> None:
        self.passages = list(passages)
        self._pid_to_passage = {p.pid: p for p in self.passages}

        texts = [self._build_passage_text(p) for p in self.passages]
        vecs = self.encoder.encode(texts)

        self.passage_vectors = {
            p.pid: vec for p, vec in zip(self.passages, vecs)
        }

    def search(self, query: str, topk: int = 5) -> list[RetrievalResult]:
        if not self.passages:
            raise ValueError("DenseRetriever has not been indexed. Call index(passages) first.")

        q_vec = self.encoder.encode([query])[0]
        scored: list[RetrievalResult] = []

        for p in self.passages:
            p_vec = self.passage_vectors[p.pid]
            score = self._cosine_similarity(q_vec, p_vec)
            scored.append(RetrievalResult(passage=p, score=score, source="dense"))

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:topk]

    def batch_search(self, queries: list[str], topk: int = 5) -> list[list[RetrievalResult]]:
        return [self.search(q, topk=topk) for q in queries]

    def encode_passages(self, passages: Iterable[Passage]) -> dict[str, list[float]]:
        """
        便于后续缓存 passage embeddings。
        """
        passages = list(passages)
        texts = [self._build_passage_text(p) for p in passages]
        vecs = self.encoder.encode(texts)
        return {p.pid: v for p, v in zip(passages, vecs)}

    def encode_queries(self, queries: list[str]) -> list[list[float]]:
        return self.encoder.encode(queries)

    def _build_passage_text(self, passage: Passage) -> str:
        """
        dense 检索时可把 title 和 sentence 一起编码，增强实体信息。
        """
        return f"{passage.title}. {passage.text}"

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))
