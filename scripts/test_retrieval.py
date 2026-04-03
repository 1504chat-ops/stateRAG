from data.twowiki import load_twowiki_examples, build_oracle_corpus
from retrieval.lexical import LexicalRetriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever

examples = load_twowiki_examples("/home/zjw/2wiki_run/data/dev.json")
example = examples[0]

passages = build_oracle_corpus(example)

print("QID:", example.qid)
print("Question:", example.question)
print()

lex = LexicalRetriever()
lex.index(passages)
lex_results = lex.search(example.question, topk=5)

print("=== Lexical ===")
for r in lex_results:
    print(r.score, r.passage.title, r.passage.sent_id, r.passage.text)

dense = DenseRetriever()
dense.index(passages)
dense_results = dense.search(example.question, topk=5)

print("\n=== Dense ===")
for r in dense_results:
    print(r.score, r.passage.title, r.passage.sent_id, r.passage.text)

hybrid = HybridRetriever()
hybrid.index(passages)
hybrid_results = hybrid.search(example.question, topk=5)

print("\n=== Hybrid ===")
for r in hybrid_results:
    print(r.score, r.passage.title, r.passage.sent_id, r.passage.text)
