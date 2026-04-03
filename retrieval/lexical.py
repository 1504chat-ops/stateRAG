from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from data.twowiki import Passage


_WORD_RE = re.compile(r"\w+")


def simple_tokenize(text: str) -> list[str]:
    """
    最简 tokenizer:
    - lower
    - 提取 \w+
    """
    return _WORD_RE.findall(text.lower())


@dataclass
class RetrievalResult:
    """
    检索返回结果。
    """
    passage: Passage
    score: float
    source: str = "lexical"


class LexicalRetriever:
    """
    第一版最小可运行 lexical retriever。
    默认使用一个轻量 BM25 风格打分。
    适用于:
    - 2Wiki oracle context
    - 小规模调试
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

        self.passages: list[Passage] = []
        self.doc_tokens: dict[str, list[str]] = {}
        self.doc_len: dict[str, int] = {}
        self.df: Counter[str] = Counter()
        self.avgdl: float = 0.0
        self._pid_to_passage: dict[str, Passage] = {}

    def index(self, passages: Iterable[Passage]) -> None:
        """
        建立轻量倒排统计。
        """
        self.passages = list(passages)
        self.doc_tokens.clear()
        self.doc_len.clear()
        self.df.clear()
        self._pid_to_passage = {p.pid: p for p in self.passages}

        total_len = 0
        for p in self.passages:
            tokens = simple_tokenize(p.text)
            self.doc_tokens[p.pid] = tokens
            self.doc_len[p.pid] = len(tokens)
            total_len += len(tokens)

            seen = set(tokens)
            for tok in seen:
                self.df[tok] += 1

        self.avgdl = total_len / max(len(self.passages), 1)

    def search(self, query: str, topk: int = 5) -> list[RetrievalResult]:
        """
        返回 top-k lexical 检索结果。
        """
        if not self.passages:
            raise ValueError("LexicalRetriever has not been indexed. Call index(passages) first.")

        q_tokens = simple_tokenize(query)
        if not q_tokens:
            return []

        scored: list[RetrievalResult] = []
        for p in self.passages:
            score = self._bm25_score(q_tokens, p.pid)
            if score > 0:
                scored.append(RetrievalResult(passage=p, score=score, source="lexical"))

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:topk]

    def batch_search(self, queries: list[str], topk: int = 5) -> list[list[RetrievalResult]]:
        """
        批量检索。
        """
        return [self.search(q, topk=topk) for q in queries]

    def _bm25_score(self, q_tokens: list[str], pid: str) -> float:
        """
        轻量 BM25。
        """
        tokens = self.doc_tokens[pid]
        tf = Counter(tokens)
        dl = self.doc_len[pid]
        N = max(len(self.passages), 1)

        score = 0.0
        for tok in q_tokens:
            if tok not in tf:
                continue

            df = self.df.get(tok, 0)
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            freq = tf[tok]

            denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-8))
            score += idf * (freq * (self.k1 + 1)) / max(denom, 1e-8)

        return score


class KeywordOverlapRetriever:
    """
    更简单的 baseline：
    直接按 query token 和 passage token 的重叠数打分。
    可用于 sanity check。
    """

    def __init__(self):
        self.passages: list[Passage] = []
        self.doc_token_sets: dict[str, set[str]] = {}

    def index(self, passages: Iterable[Passage]) -> None:
        self.passages = list(passages)
        self.doc_token_sets = {
            p.pid: set(simple_tokenize(p.text))
            for p in self.passages
        }

    def search(self, query: str, topk: int = 5) -> list[RetrievalResult]:
        if not self.passages:
            raise ValueError("KeywordOverlapRetriever has not been indexed. Call index(passages) first.")

        q_set = set(simple_tokenize(query))
        scored: list[RetrievalResult] = []

        for p in self.passages:
            score = float(len(q_set & self.doc_token_sets[p.pid]))
            if score > 0:
                scored.append(RetrievalResult(passage=p, score=score, source="lexical_overlap"))

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:topk]
