from data.twowiki import load_twowiki_examples, build_oracle_corpus
from retrieval.hybrid import HybridRetriever
from ecsg.clustering import cluster_passages_by_title
from ecsg.graph_builder import ECSGBuilder

examples = load_twowiki_examples("/home/zjw/2wiki_run/data/dev.json")

example = examples[0]

passages = build_oracle_corpus(example)

retriever = HybridRetriever()
retriever.index(passages)
results = retriever.search(example.question, topk=10)

retrieved_passages = [r.passage for r in results]

clusters = cluster_passages_by_title(
    question=example.question,
    passages=retrieved_passages,
)

builder = ECSGBuilder()
ecsg = builder.build(
    question=example.question,
    clusters=clusters,
)

print("Question:", ecsg.question)
print("Backbone:", ecsg.backbone)
print("Gap slots:", ecsg.gap_slots)
print()

print("=== Clusters ===")
for cid, cluster in ecsg.clusters.items():
    print(f"[{cid}]")
    print(" role:", cluster.role)
    print(" summary:", cluster.summary)
    print(" state:", cluster.state.to_dict())
    print(" linked_subquestions:", cluster.linked_subquestions)
    print(" risk_note:", cluster.risk_note)
    print()

print("=== Edges ===")
for e in ecsg.edges:
    print(e.to_dict())
