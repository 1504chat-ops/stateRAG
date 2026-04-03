from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class Passage:
    """
    最小 passage 单元。
    在 2Wiki 的 oracle-context 设置下，通常对应一个 sentence。
    """
    pid: str
    title: str
    sent_id: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TwoWikiExample:
    """
    2WikiMultihopQA 的统一样本表示。
    """
    qid: str
    question: str
    answer: str = ""
    supporting_facts: list[list[Any]] = field(default_factory=list)
    evidences: list[Any] = field(default_factory=list)
    context: list[list[Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def build_passages(self) -> list[Passage]:
        """
        将 context 展平成 sentence-level passages。
        2Wiki context 格式通常是:
        [
            [title_1, [sent_0, sent_1, ...]],
            [title_2, [sent_0, sent_1, ...]],
        ]
        """
        passages: list[Passage] = []

        for item in self.context:
            if not isinstance(item, list) or len(item) != 2:
                continue

            title, sentences = item
            if not isinstance(sentences, list):
                continue

            for sent_id, text in enumerate(sentences):
                passages.append(
                    Passage(
                        pid=f"{self.qid}::{title}::{sent_id}",
                        title=title,
                        sent_id=sent_id,
                        text=text,
                        metadata={"qid": self.qid},
                    )
                )

        return passages

    def get_gold_supporting_passage_ids(self) -> set[str]:
        """
        将 gold supporting facts 转成 pid 集合，方便训练/评测时比对。
        supporting_facts 通常形如:
        [
            ["Some Title", 0],
            ["Another Title", 2]
        ]
        """
        gold_ids: set[str] = set()
        for item in self.supporting_facts:
            if not isinstance(item, list) or len(item) != 2:
                continue
            title, sent_id = item
            gold_ids.add(f"{self.qid}::{title}::{sent_id}")
        return gold_ids

    def find_passage_by_title_sent(self, title: str, sent_id: int) -> Passage | None:
        """
        根据 title 和 sent_id 找对应 passage。
        """
        for p in self.build_passages():
            if p.title == title and p.sent_id == sent_id:
                return p
        return None


def load_twowiki_examples(path: str | Path) -> list[TwoWikiExample]:
    """
    从 json 文件加载 2Wiki 样本列表。
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    examples: list[TwoWikiExample] = []
    for raw in data:
        examples.append(_parse_example(raw))
    return examples


def iter_twowiki_examples(path: str | Path) -> Iterable[TwoWikiExample]:
    """
    迭代式读取接口。
    当前实现仍是一次性 json.load，后续可以替换成 jsonl 流式版本。
    """
    yield from load_twowiki_examples(path)


def load_single_example(path: str | Path, qid: str) -> TwoWikiExample | None:
    """
    按 qid 加载单个样本。
    """
    for ex in load_twowiki_examples(path):
        if ex.qid == qid:
            return ex
    return None


def build_oracle_corpus(example: TwoWikiExample) -> list[Passage]:
    """
    返回样本自己的 context 作为 oracle 检索语料。
    """
    return example.build_passages()


def build_prediction_stub(example: TwoWikiExample) -> dict[str, Any]:
    """
    构造一个空的预测结构，方便后面接官方评测输出格式。
    """
    return {
        "id": example.qid,
        "question": example.question,
        "answer": "",
        "sp": [],
        "evidence": [],
    }


def _parse_example(raw: dict[str, Any]) -> TwoWikiExample:
    """
    将原始 json 样本转成统一对象。
    """
    return TwoWikiExample(
        qid=str(raw.get("_id", "")),
        question=raw.get("question", ""),
        answer=raw.get("answer", ""),
        supporting_facts=raw.get("supporting_facts", []) or [],
        evidences=raw.get("evidences", []) or [],
        context=raw.get("context", []) or [],
        raw=raw,
    )
