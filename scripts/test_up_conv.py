from copy import deepcopy

from data.twowiki import load_twowiki_examples, build_oracle_corpus
from retrieval.hybrid import HybridRetriever
from ecsg.clustering import cluster_passages_by_title
from ecsg.graph_builder import ECSGBuilder
from ecsg.updater import ECSGUpdater
from ecsg.convergence import ECSGConvergenceChecker

examples = load_twowiki_examples("/home/zjw/2wiki_run/data/dev.json")
example = examples[0]

passages = build_oracle_corpus(example)

retriever = HybridRetriever()
retriever.index(passages)

# 第 1 轮
initial_results = retriever.search(example.question, topk=5)
initial_passages = [r.passage for r in initial_results]

clusters = cluster_passages_by_title(example.question, initial_passages)
builder = ECSGBuilder()
ecsg = builder.build(example.question, clusters)

updater = ECSGUpdater(builder=builder)
checker = ECSGConvergenceChecker()

print("=== Iteration 0 ===")
print("Backbone:", ecsg.backbone)
print("Gap slots:", ecsg.gap_slots)

prev_ecsg = None

for it in range(1, 5):
    stop, info = checker.should_stop(ecsg, iteration=it, prev_ecsg=prev_ecsg)
    print(f"\n=== Before Iteration {it} ===")
    print("Should stop:", stop)
    print("Info:", info)

    if stop:
        break

    prev_ecsg = deepcopy(ecsg)

    # 这里先用一个非常简单的 follow-up query 策略
    followup_queries = [example.question]
    for gap in ecsg.gap_slots[:2]:
        followup_queries.append(gap.replace("missing_entity::", "").replace("missing_bridge::", ""))

    new_results = []
    seen = {p.pid for c in ecsg.clusters.values() for p in c.passages}

    for q in followup_queries:
        rs = retriever.search(q, topk=5)
        for r in rs:
            if r.passage.pid not in seen:
                new_results.append(r.passage)
                seen.add(r.passage.pid)

    ecsg = updater.update_with_passages(ecsg, new_results)

    print(f"=== After Iteration {it} ===")
    print("Backbone:", ecsg.backbone)
    print("Gap slots:", ecsg.gap_slots)
    print("Num clusters:", len(ecsg.clusters))
    print("Num edges:", len(ecsg.edges))
