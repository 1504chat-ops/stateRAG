from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data.twowiki import build_oracle_corpus, load_twowiki_examples
from ecsg.clustering import cluster_passages_by_title
from ecsg.graph_builder import ECSGBuilder
from eip.exporter import EIPExporter
from evaluation.twowiki_adapter import TwoWikiPredictionAdapter
from generation.answerer import HeuristicAnswerer
from retrieval.hybrid import HybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run StateRAG-Lite on 2WikiMultihopQA and export prediction.json"
    )

    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to 2Wiki JSON file, e.g. data/2wikimultihopqa/dev.json",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save official-format prediction json",
    )
    parser.add_argument(
        "--debug_path",
        type=str,
        default="",
        help="Optional path to save per-example debug jsonl",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Top-k retrieval passages in oracle context",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=-1,
        help="If > 0, only evaluate the first N examples",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["lexical", "dense", "hybrid"],
        help="Retriever mode",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress and sample predictions",
    )

    return parser.parse_args()


def run_pipeline_for_example(
    example,
    retriever_mode: str = "hybrid",
    topk: int = 10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    对单个样本运行:
    retrieval -> cluster -> ECSG -> EIP -> answer

    返回:
    - prediction: 官方需要的单样本输出片段
    - trace: 调试信息
    """
    # 1. oracle corpus
    passages = build_oracle_corpus(example)

    # 2. retrieval
    retriever = HybridRetriever()
    retriever.index(passages)
    retrieval_results = retriever.search_mode(
        query=example.question,
        mode=retriever_mode,
        topk=topk,
    )

    retrieved_passages = [r.passage for r in retrieval_results]

    # 3. clustering
    clusters = cluster_passages_by_title(
        question=example.question,
        passages=retrieved_passages,
    )

    # 4. ECSG
    builder = ECSGBuilder()
    ecsg = builder.build(
        question=example.question,
        clusters=clusters,
    )

    # 5. EIP
    exporter = EIPExporter()
    eip = exporter.export(ecsg)

    # 6. answer
    answerer = HeuristicAnswerer()
    prediction = answerer.answer(eip)

    trace = {
        "retrieval": [
            {
                "title": r.passage.title,
                "sent_id": r.passage.sent_id,
                "score": r.score,
                "source": r.source,
                "text": r.passage.text,
            }
            for r in retrieval_results
        ],
        "ecsg": ecsg.to_dict(),
        "eip": eip.to_dict(),
    }

    return prediction, trace


def main() -> None:
    args = parse_args()

    examples = load_twowiki_examples(args.data_path)
    if args.max_examples > 0:
        examples = examples[: args.max_examples]

    adapter = TwoWikiPredictionAdapter()
    debug_records: list[dict[str, Any]] = []

    total = len(examples)
    print(f"Loaded {total} examples from: {args.data_path}")

    for idx, example in enumerate(examples, start=1):
        prediction, trace = run_pipeline_for_example(
            example=example,
            retriever_mode=args.mode,
            topk=args.topk,
        )

        adapter.add_prediction(example, prediction)

        if args.debug_path:
            debug_record = adapter.build_single_debug_record(example, prediction)
            debug_record["trace"] = trace
            debug_records.append(debug_record)

        if args.verbose:
            print("=" * 80)
            print(f"[{idx}/{total}] QID: {example.qid}")
            print("Question:", example.question)
            print("Gold Answer:", example.answer)
            print("Pred Answer:", prediction.get("answer", ""))
            print("Pred SP:", prediction.get("sp", []))
            print("Pred Evidence:", prediction.get("evidence", []))

    adapter.save(args.output_path)
    print(f"Saved official prediction file to: {args.output_path}")

    if args.debug_path:
        adapter.save_debug_records(debug_records, args.debug_path)
        print(f"Saved debug records to: {args.debug_path}")

    print("Done.")


if __name__ == "__main__":
    main()
