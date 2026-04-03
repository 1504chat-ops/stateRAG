from data.twowiki import load_twowiki_examples, build_oracle_corpus
from retrieval.hybrid import HybridRetriever
from ecsg.clustering import cluster_passages_by_title
from ecsg.graph_builder import ECSGBuilder
from eip.exporter import EIPExporter
from generation.answerer import HeuristicAnswerer

examples = load_twowiki_examples("/home/zjw/2wiki_run/data/dev.json")
example = examples[0]

# 1. oracle retrieval
passages = build_oracle_corpus(example)
retriever = HybridRetriever()
retriever.index(passages)
results = retriever.search(example.question, topk=10)

retrieved_passages = [r.passage for r in results]

# 2. build ECSG
clusters = cluster_passages_by_title(example.question, retrieved_passages)
builder = ECSGBuilder()
ecsg = builder.build(example.question, clusters)

# 3. export EIP
exporter = EIPExporter()
eip = exporter.export(ecsg)

# 4. answer
answerer = HeuristicAnswerer()
pred = answerer.answer_with_trace(eip)

print("Question:", example.question)
print("Gold Answer:", example.answer)
print("Predicted Answer:", pred["answer"])
print("Supporting Facts:", pred["sp"])
print("Evidence:", pred["evidence"])
print("Trace:", pred["trace"])
