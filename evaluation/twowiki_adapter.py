from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data.twowiki import TwoWikiExample


class TwoWikiPredictionAdapter:
    """
    将系统输出适配成 2Wiki 官方评测格式。

    官方预测文件通常要求：
    {
      "answer": {
        "<qid>": "<pred_answer>"
      },
      "sp": {
        "<qid>": [["Title", 0], ["Title2", 3]]
      },
      "evidence": {
        "<qid>": [["head", "relation", "tail"], ...]
      }
    }
    """

    def __init__(self):
        self.pred_answer: dict[str, str] = {}
        self.pred_sp: dict[str, list[list[Any]]] = {}
        self.pred_evidence: dict[str, list[list[str]]] = {}

    def add_prediction(
        self,
        example: TwoWikiExample,
        prediction: dict[str, Any],
    ) -> None:
        """
        添加单个样本预测结果。

        prediction 预期格式：
        {
          "answer": str,
          "sp": [[title, sent_id], ...],
          "evidence": [[head, relation, tail], ...]
        }
        """
        qid = example.qid

        answer = self._normalize_answer(prediction.get("answer", ""))
        sp = self._normalize_supporting_facts(prediction.get("sp", []))
        evidence = self._normalize_evidence(prediction.get("evidence", []))

        self.pred_answer[qid] = answer
        self.pred_sp[qid] = sp
        self.pred_evidence[qid] = evidence

    def build(self) -> dict[str, Any]:
        """
        返回官方评测所需的预测字典。
        """
        return {
            "answer": self.pred_answer,
            "sp": self.pred_sp,
            "evidence": self.pred_evidence,
        }

    def save(self, output_path: str | Path) -> None:
        """
        保存 prediction.json
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(self.build(), f, ensure_ascii=False, indent=2)

    def build_single_debug_record(
        self,
        example: TwoWikiExample,
        prediction: dict[str, Any],
    ) -> dict[str, Any]:
        """
        生成便于调试的单样本记录，不用于官方评测。
        """
        return {
            "id": example.qid,
            "question": example.question,
            "gold_answer": example.answer,
            "gold_sp": example.supporting_facts,
            "gold_evidences": example.evidences,
            "pred_answer": self._normalize_answer(prediction.get("answer", "")),
            "pred_sp": self._normalize_supporting_facts(prediction.get("sp", [])),
            "pred_evidence": self._normalize_evidence(prediction.get("evidence", [])),
        }

    def save_debug_records(
        self,
        records: list[dict[str, Any]],
        output_path: str | Path,
    ) -> None:
        """
        保存调试用 jsonl 文件。
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _normalize_answer(self, answer: Any) -> str:
        if answer is None:
            return ""
        return str(answer).strip()

    def _normalize_supporting_facts(self, sp: Any) -> list[list[Any]]:
        """
        规范 supporting facts:
        - 保证是 [[title, sent_id], ...]
        - sent_id 尽量转 int
        - 去重
        """
        if not isinstance(sp, list):
            return []

        normalized: list[list[Any]] = []
        seen: set[tuple[str, int]] = set()

        for item in sp:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue

            title = str(item[0]).strip()
            try:
                sent_id = int(item[1])
            except (TypeError, ValueError):
                continue

            key = (title, sent_id)
            if not title or key in seen:
                continue

            seen.add(key)
            normalized.append([title, sent_id])

        return normalized

    def _normalize_evidence(self, evidence: Any) -> list[list[str]]:
        """
        规范 evidence:
        - 保证是 [[head, relation, tail], ...]
        - 每项转成字符串
        - 去重
        """
        if not isinstance(evidence, list):
            return []

        normalized: list[list[str]] = []
        seen: set[tuple[str, str, str]] = set()

        for item in evidence:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                continue

            head = str(item[0]).strip()
            relation = str(item[1]).strip()
            tail = str(item[2]).strip()

            key = (head, relation, tail)
            if not head or not relation or not tail or key in seen:
                continue

            seen.add(key)
            normalized.append([head, relation, tail])

        return normalized


def build_empty_prediction_dict(examples: list[TwoWikiExample]) -> dict[str, Any]:
    """
    构造空预测结构，便于 sanity check。
    """
    return {
        "answer": {ex.qid: "" for ex in examples},
        "sp": {ex.qid: [] for ex in examples},
        "evidence": {ex.qid: [] for ex in examples},
    }


def save_prediction_dict(prediction: dict[str, Any], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(prediction, f, ensure_ascii=False, indent=2)
