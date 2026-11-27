# Retrieval ablation (n=49 answerable, non-lookup questions; planner and gate off)

| Chunking | Embedder | Retriever | Recall@5 | Ctx precision | MRR | Fact coverage |
|---|---|---|---|---|---|---|
| fixed | lsa-32 | dense | 59% | 56% | 0.56 | 67% |
| fixed | n/a | BM25 | 62% | 61% | 0.61 | 68% |
| fixed | lsa-32 | hybrid (RRF) | 61% | 60% | 0.59 | 66% |
| fixed | lsa-64 | dense | 61% | 62% | 0.62 | 66% |
| fixed | lsa-64 | hybrid (RRF) | 62% | 61% | 0.61 | 66% |
| fixed | lsa-128 | dense | 61% | 62% | 0.62 | 66% |
| fixed | lsa-128 | hybrid (RRF) | 62% | 61% | 0.61 | 66% |
| fixed | lsa-256 | dense | 61% | 62% | 0.62 | 66% |
| fixed | lsa-256 | hybrid (RRF) | 62% | 61% | 0.61 | 66% |
| sentence | lsa-32 | dense | 92% | 82% | 0.82 | 75% |
| sentence | n/a | BM25 | 93% | 87% | 0.87 | 75% |
| sentence | lsa-32 | hybrid (RRF) | 94% | 86% | 0.86 | 76% |
| sentence | lsa-64 | dense | 92% | 85% | 0.85 | 75% |
| sentence | lsa-64 | hybrid (RRF) | 92% | 86% | 0.86 | 75% |
| sentence | lsa-128 | dense | 92% | 85% | 0.85 | 75% |
| sentence | lsa-128 | hybrid (RRF) | 92% | 85% | 0.85 | 75% |
| sentence | lsa-256 | dense | 92% | 85% | 0.85 | 75% |
| sentence | lsa-256 | hybrid (RRF) | 92% | 85% | 0.85 | 75% |
| parent | lsa-32 | dense | 92% | 82% | 0.82 | 75% |
| parent | n/a | BM25 | 93% | 87% | 0.87 | 75% |
| parent | lsa-32 | hybrid (RRF) | 94% | 86% | 0.86 | 76% |
| parent | lsa-64 | dense | 92% | 85% | 0.85 | 75% |
| parent | lsa-64 | hybrid (RRF) | 92% | 86% | 0.86 | 75% |
| parent | lsa-128 | dense | 92% | 85% | 0.85 | 75% |
| parent | lsa-128 | hybrid (RRF) | 92% | 85% | 0.85 | 75% |
| parent | lsa-256 | dense | 92% | 85% | 0.85 | 75% |
| parent | lsa-256 | hybrid (RRF) | 92% | 85% | 0.85 | 75% |
