# Hybrid RAG for Legal & Regulatory Compliance

Citation-backed legal assistant over **real** regulatory text: the DPDP Act 2023, the SEBI Cybersecurity & Cyber Resilience Framework (CSCRF, 2024) and the SEBI Cloud Framework (2023). Hybrid dense + BM25 retrieval fused with RRF, parent-document chunking, rule-based query planning, citation-enforced generation with abstention, a Streamlit UI and an ablation harness against a naive single-retriever baseline.

Mini project for **UE24AM343AB5 — Prompt Engineering and Optimization for Generative AI**, Dept. of CSE (AI & ML), PES University.

| | |
|---|---|
| **Authors** | Anarghyaa Kashyap, Annanya Babu |
| **Faculty** | Chetana Srinivas |
| **Problem statement** | No. 5 — Multi-Vector Store Hybrid RAG for Legal and Regulatory Compliance |
| **Report** | `docs/` (IEEE conference format, 7 pages) |

> Not legal advice. The system is a finding aid: it surfaces provisions for a human to read and does not interpret them.

## Quick start
```
pip install -r requirements.txt
python scripts/prepare_corpus.py      # PDFs -> data/corpus/*.txt (already done; PDF paths are arguments)
python scripts/run_eval.py --out results_real
streamlit run app.py
pytest -q tests
```
`data/demo_corpus/` holds a small fictional corpus used by the original tests.

## What problem this solves

Two things break when standard RAG is pointed at statutory text.

**Exact references get diluted.** A compliance question usually names a provision — Section 8(6), Standard `RS.CO.S2`. Dense retrieval places 8(5), 8(6) and 8(7) at almost the same point in embedding space, so it returns the right area of law and the wrong sub-section. BM25 matches the identifier exactly but fails on paraphrase. Running both and fusing the rankings covers each one's blind spot.

**Answers cannot be checked.** An answer with no source costs as much to verify as doing the research by hand. Every provision here keeps its legal identifier from parse time onwards, so each output sentence can carry the reference it came from.

## Corpus (323 provisions)
| Document | Provisions | Unit |
|---|---|---|
| DPDP Act 2023 | 51 | Section (sub-sections quotable as `8(5)`), Schedule items |
| SEBI CSCRF 2024 | 166 | Objective / Standard (e.g. `RS.CO.S2`) / Box Item |
| SEBI Cloud Framework 2023 | 106 | Circular paragraph, Principle items (`P3.4`) |

**Not indexed:** CSCRF Part II guidelines, Part III formats, Part IV annexures, Table 25 and appendices, the Cloud Framework annexures, and the DPDP Rules (the Rules prescribe breach-notification times, so those questions can only be answered "as prescribed").

**Extraction caveats:** text comes from `pypdf`. Hindi text and DPDP margin headings are removed; some PDF word-splits remain (about 89 were repaired automatically, a few rare ones such as "f ormulate" persist). Check quotes against the PDF before relying on them.

## Results (lsa-128 embedder)
Dev, held-out v1 and held-out v2 were all seen while tuning the gate/glossary, so only the **blind test** (12 questions, written after the system was frozen, run once) is a fair number. All sets are tiny; treat the percentages as indicative, not precise. Gold labels were written by the authors and need a human spot-check.

**Blind test (n=12)**
| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 67% | 54% | 25% | 21% | 92% | 0% | 0% | 58% | 2.4 |
| + cited generation & abstention | 92% | 76% | 75% | 54% | 100% | 0% | 75% | 22% | 3.6 |

**Held-out v2 (n=10, partly tuned)**
| System | Ctx recall@5 | Ctx precision | Fact coverage | Citation precision | Faithfulness | False refusals | OOS abstained | Unsupported answers | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline | 75% | 53% | 38% | 25% | 100% | 0% | 0% | 50% | 2.5 |
| + cited generation & abstention | 88% | 73% | 75% | 75% | 100% | 0% | 0% | 30% | 4.3 |

Full tables for all four sets: `results_real/REPORT.md`.

### What the numbers say
- The ladder works as intended on retrieval and citations: hybrid + planning lifts fact coverage and citation precision over the naive baseline; cited generation roughly doubles citation precision again.
- Faithfulness is 100% with cited generation (extractive answers), which is close to guaranteed by construction rather than evidence of quality.
- **Abstention is the weak point.** The evidence gate is lexical. It refuses questions with unseen vocabulary (GDPR, maternity, password) but passes out-of-scope questions assembled from words that each occur in the corpus. On the blind test it correctly abstained on insider trading, HIPAA and income tax, then answered *"What is the notice period for resigning from a company?"* citing `DPDP-2023 §22`, which concerns appeals to the Appellate Tribunal. Fixing that needs a semantic check: neural embeddings plus a similarity threshold, or the LLM generator with its verifier.
- Lexical (LSA) embeddings are weak, so the dense and sparse legs fail together rather than independently and hybrid is only slightly better than BM25 alone. Try `python scripts/run_ablation.py st:BAAI/bge-small-en-v1.5` on a machine with Hugging Face access; this was not run here.
- The answer is extractive and picks sentences by concept coverage, so it can quote the right provision but the wrong sub-clause (e.g. the breach-time question cites Section 8 but surfaces sub-section 5 rather than 6).

## Architecture

```
PDFs → text extraction → provision parser → parent-doc chunking ─┬→ embeddings → FAISS index
                         (assigns §8, DE.CM.S1, P4.2)            └→ BM25 indexer → BM25 index

query → planner → ┬→ dense retrieval ─┬→ RRF fusion → evidence gate ─┬→ cited generator → answer + citations
                  └→ BM25 retrieval  ─┘                              └→ abstain
```

`legalrag/` : `corpus` (parsing, provision uids), `chunking` (fixed / sentence / parent-document), `embeddings` (LSA, pluggable sentence-transformers), `index` (FAISS + BM25 + RRF), `rewrite` (query planner, glossary), `generate` (cited generator, naive baseline, LLM generator with verifier), `pipeline`, `evaluate`.

## Repository layout
```
legalrag/      core library
scripts/       corpus preparation, evaluation, ablation
data/corpus/   extracted regulatory text (323 provisions)
data/eval_real/ four question splits (40 questions)
results_real/  evaluation output on the real corpus
tests/         unit tests
app.py         Streamlit demo
```

## Limitations
- Not legal advice; extractive answers only.
- The glossary and planner are rule-based and tuned to this vocabulary.
- The LLM generator (`anthropic_llm`) is implemented but untested live.
- Small evaluation sets; single annotator; no inter-annotator agreement.

## Source documents
- The Digital Personal Data Protection Act, 2023 (Act No. 22 of 2023), MeitY, Government of India.
- Cybersecurity and Cyber Resilience Framework (CSCRF) for SEBI Regulated Entities, SEBI, 2024.
- Framework for Adoption of Cloud Services by SEBI Regulated Entities, SEBI, 2023.

Source texts are Government of India and SEBI publications, reproduced here for academic use.
