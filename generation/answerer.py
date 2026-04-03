from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from eip.exporter import EIP


@dataclass
class AnswererConfig:
    """
    生成配置。
    """
    max_supporting_facts: int = 5
    max_evidence_tuples: int = 5
    conservative_mode: bool = True


class HeuristicAnswerer:
    """
    第一版最小可运行 Answerer。

    这不是最终 LLM Answerer，而是一个结构化启发式 answerer，用于：
    1. 跑通 ECSG -> EIP -> prediction
    2. 调试 supporting facts / evidence 输出链路
    3. 为后续 LLM prompt answerer 提供统一接口

    输出包含：
    - answer
    - sp
    - evidence
    """

    def __init__(self, config: AnswererConfig | None = None):
        self.config = config or AnswererConfig()

    def answer(self, eip: EIP) -> dict[str, Any]:
        """
        输入 EIP，输出:
        {
          "answer": str,
          "sp": [[title, sent_id], ...],
          "evidence": [[head, relation, tail], ...]
        }
        """
        supporting_facts = self._select_supporting_facts(eip)
        evidence = self._extract_evidence_tuples(eip)
        answer = self._compose_answer(eip, supporting_facts, evidence)

        return {
            "answer": answer,
            "sp": supporting_facts,
            "evidence": evidence,
        }

    def answer_with_trace(self, eip: EIP) -> dict[str, Any]:
        """
        带推理痕迹的调试输出。
        """
        pred = self.answer(eip)
        pred["trace"] = {
            "query_frame": eip.query_frame,
            "evidence_backbone": eip.evidence_backbone,
            "reasoning_skeleton": eip.reasoning_skeleton,
            "answer_policy": eip.answer_policy,
        }
        return pred

    def _compose_answer(
        self,
        eip: EIP,
        supporting_facts: list[list[Any]],
        evidence: list[list[str]],
    ) -> str:
        """
        第一版答案合成策略：
        - 优先选 backbone 中最高置信 cluster 的首条 grounding sentence
        - 如果是比较题，尝试用两条 backbone 支撑句组合
        - 如果证据不足且 conservative_mode=True，则返回保守答案
        """
        cards = sorted(
            eip.cluster_cards,
            key=lambda c: c.confidence,
            reverse=True,
        )

        if not cards:
            return "insufficient evidence"

        task_type = str(eip.query_frame.get("task_type", "multihop_qa"))
        has_gap = bool(eip.query_frame.get("remaining_gaps"))

        if self.config.conservative_mode and has_gap and len(cards) < 2:
            return "insufficient evidence"

        # comparison 题：尝试从前两个 cluster summary 组合
        if task_type == "comparison" and len(cards) >= 2:
            s1 = self._clean_text(cards[0].summary)
            s2 = self._clean_text(cards[1].summary)
            return f"Based on the evidence, the answer is supported by: {s1} | {s2}"

        # 默认：返回最高置信 cluster 的 summary / grounding
        top_card = cards[0]
        if top_card.summary.strip():
            return self._clean_text(top_card.summary)

        grounding = top_card.grounding_passages
        if grounding:
            return self._clean_text(grounding[0]["text"])

        return "insufficient evidence"

    def _select_supporting_facts(self, eip: EIP) -> list[list[Any]]:
        """
        从 grounding panel 中直接抽 supporting facts。
        格式:
        [[title, sent_id], ...]
        """
        facts: list[list[Any]] = []
        seen: set[tuple[str, int]] = set()

        # backbone 优先
        backbone_cards = [c for c in eip.cluster_cards if c.cid in eip.evidence_backbone]
        other_cards = [c for c in eip.cluster_cards if c.cid not in eip.evidence_backbone]

        ordered_cards = backbone_cards + other_cards

        for card in ordered_cards:
            for gp in card.grounding_passages:
                pair = (gp["title"], int(gp["sent_id"]))
                if pair in seen:
                    continue
                seen.add(pair)
                facts.append([gp["title"], int(gp["sent_id"])])
                if len(facts) >= self.config.max_supporting_facts:
                    return facts

        return facts

    def _extract_evidence_tuples(self, eip: EIP) -> list[list[str]]:
        """
        从 grounding passages 中启发式抽 evidence triples。
        第一版很保守：
        - 用 title 作为 head 候选
        - 用简单关系模板识别 relation
        - 用句中名词短片段作为 tail 候选
        """
        tuples: list[list[str]] = []
        seen: set[tuple[str, str, str]] = set()

        relation_patterns = [
            ("born", r"\bwas born in\b|\bborn in\b"),
            ("located_in", r"\blocated in\b|\bin\b"),
            ("capital_of", r"\bcapital of\b"),
            ("member_of", r"\bmember of\b"),
            ("part_of", r"\bpart of\b"),
            ("directed_by", r"\bdirected by\b"),
            ("written_by", r"\bwritten by\b"),
            ("won", r"\bwon\b"),
            ("married_to", r"\bmarried to\b"),
            ("played_for", r"\bplayed for\b"),
            ("president_of", r"\bpresident of\b"),
        ]

        ordered_cards = sorted(
            eip.cluster_cards,
            key=lambda c: c.confidence,
            reverse=True,
        )

        for card in ordered_cards:
            for gp in card.grounding_passages:
                title = str(gp["title"])
                text = str(gp["text"])

                extracted = self._extract_from_text(title, text, relation_patterns)
                for triple in extracted:
                    key = tuple(triple)
                    if key in seen:
                        continue
                    seen.add(key)
                    tuples.append(triple)
                    if len(tuples) >= self.config.max_evidence_tuples:
                        return tuples

        return tuples

    def _extract_from_text(
        self,
        title: str,
        text: str,
        relation_patterns: list[tuple[str, str]],
    ) -> list[list[str]]:
        results: list[list[str]] = []

        for rel, pattern in relation_patterns:
            if re.search(pattern, text, flags=re.IGNORECASE):
                tail = self._extract_tail_candidate(text, pattern)
                if tail:
                    results.append([title, rel, tail])

        # 如果一句关系都没抓到，给一个非常保守的 summary triple
        if not results:
            fallback_tail = self._extract_fallback_tail(text)
            if fallback_tail:
                results.append([title, "related_to", fallback_tail])

        return results

    def _extract_tail_candidate(self, text: str, relation_pattern: str) -> str:
        """
        在 relation pattern 后面取一小段作为 tail 候选。
        """
        m = re.search(relation_pattern, text, flags=re.IGNORECASE)
        if not m:
            return ""

        tail = text[m.end():].strip(" ,.;:")
        if not tail:
            return ""

        # 截断到下一个标点或从句边界
        tail = re.split(r"[.;,]| and | but | which | who ", tail, maxsplit=1)[0].strip()
        return tail[:80].strip()

    def _extract_fallback_tail(self, text: str) -> str:
        """
        没有显式 relation 时，取句首前半段作为 related_to tail。
        """
        cleaned = self._clean_text(text)
        if not cleaned:
            return ""
        parts = re.split(r"[.;]", cleaned)
        seg = parts[0].strip()
        return seg[:80].strip()

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text
    