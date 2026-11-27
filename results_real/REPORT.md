# Evaluation report

Corpus: 3 documents, 323 provisions. Embedder: `lsa-128`.


## dev  (n=10)

_Development set: written together with the glossary, so optimistic._

| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 89% | 68% | 56% | 26% | 100% | 0% | 0% | 30% | 3.1 |
| + parent-document chunking | 89% | 78% | 61% | 30% | 100% | 0% | 0% | 20% | 3.4 |
| + hybrid BM25/RRF | 94% | 79% | 72% | 30% | 100% | 0% | 0% | 20% | 3.7 |
| + query planning | 94% | 81% | 61% | 33% | 100% | 0% | 0% | 10% | 3.9 |
| + cited generation & abstention | 94% | 81% | 72% | 76% | 100% | 0% | 100% | 11% | 4.2 |

## heldout  (n=8)

_Held-out v1: used to fix the evidence gate, so also partly tuned._

| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 83% | 43% | 50% | 22% | 94% | 0% | 0% | 50% | 2.5 |
| + parent-document chunking | 67% | 36% | 50% | 22% | 100% | 0% | 0% | 50% | 2.5 |
| + hybrid BM25/RRF | 83% | 47% | 67% | 28% | 100% | 0% | 0% | 38% | 3.3 |
| + query planning | 83% | 75% | 67% | 31% | 100% | 0% | 0% | 38% | 3.7 |
| + cited generation & abstention | 83% | 75% | 67% | 36% | 100% | 0% | 100% | 33% | 4.0 |

## heldout2  (n=10)

_Held-out v2: the first real-corpus blind set, already seen once; informed the real-corpus gate fix, so partly tuned._

| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 75% | 53% | 38% | 25% | 100% | 0% | 0% | 50% | 2.3 |
| + parent-document chunking | 75% | 62% | 50% | 40% | 100% | 0% | 0% | 40% | 2.5 |
| + hybrid BM25/RRF | 88% | 67% | 62% | 33% | 100% | 0% | 0% | 30% | 3.4 |
| + query planning | 88% | 73% | 75% | 42% | 100% | 0% | 0% | 30% | 3.4 |
| + cited generation & abstention | 88% | 73% | 75% | 75% | 100% | 0% | 0% | 30% | 4.0 |

## test  (n=12)

_Blind test: written after the system was frozen, run once. Headline numbers._

| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 67% | 54% | 25% | 21% | 92% | 0% | 0% | 58% | 2.2 |
| + parent-document chunking | 67% | 44% | 25% | 17% | 100% | 0% | 0% | 67% | 2.5 |
| + hybrid BM25/RRF | 79% | 60% | 50% | 29% | 100% | 0% | 0% | 50% | 3.3 |
| + query planning | 92% | 76% | 75% | 40% | 100% | 0% | 0% | 33% | 3.4 |
| + cited generation & abstention | 92% | 76% | 75% | 54% | 100% | 0% | 75% | 22% | 3.7 |
