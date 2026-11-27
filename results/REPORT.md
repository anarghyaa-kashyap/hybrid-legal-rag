# Evaluation report

Corpus: 4 documents, 69 provisions. Embedder: `lsa-128`.


## dev  (n=30)

_Development set: written together with the glossary, so optimistic._

| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 68% | 68% | 54% | 25% | 75% | 0% | 0% | 37% | 0.9 |
| + parent-document chunking | 94% | 87% | 66% | 36% | 100% | 0% | 0% | 23% | 0.9 |
| + hybrid BM25/RRF | 94% | 86% | 66% | 36% | 100% | 0% | 0% | 23% | 1.0 |
| + query planning | 100% | 97% | 74% | 41% | 100% | 0% | 0% | 17% | 1.3 |
| + cited generation & abstention | 100% | 97% | 98% | 92% | 100% | 0% | 100% | 0% | 1.5 |

## heldout  (n=20)

_Held-out v1: used to fix the evidence gate, so also partly tuned._

| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 50% | 46% | 62% | 17% | 73% | 0% | 0% | 60% | 1.4 |
| + parent-document chunking | 88% | 80% | 75% | 29% | 100% | 0% | 0% | 30% | 0.8 |
| + hybrid BM25/RRF | 88% | 81% | 75% | 29% | 100% | 0% | 0% | 30% | 0.9 |
| + query planning | 94% | 81% | 81% | 31% | 100% | 0% | 0% | 25% | 1.0 |
| + cited generation & abstention | 94% | 81% | 88% | 72% | 100% | 0% | 100% | 12% | 1.2 |

## test  (n=24)

_Blind test: written after the system was frozen, run once. Headline numbers._

| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 67% | 68% | 70% | 24% | 75% | 0% | 0% | 50% | 0.8 |
| + parent-document chunking | 98% | 93% | 86% | 39% | 100% | 0% | 0% | 29% | 0.8 |
| + hybrid BM25/RRF | 98% | 93% | 86% | 39% | 100% | 0% | 0% | 29% | 1.1 |
| + query planning | 100% | 94% | 88% | 41% | 100% | 0% | 0% | 29% | 1.2 |
| + cited generation & abstention | 100% | 94% | 84% | 87% | 100% | 12% | 86% | 6% | 1.1 |
