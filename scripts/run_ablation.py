"""Retrieval ablation: chunking x retriever x embedding size, on all answerable questions pooled.

Planner/gate are OFF so that only the retrieval design differs.
"""
import json, sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from legalrag import build_system, load_corpus  # noqa: E402
from legalrag.evaluate import evaluate, load_questions  # noqa: E402
from legalrag.pipeline import Config  # noqa: E402

def main():
    embedders = sys.argv[1:] or ["lsa-32", "lsa-64", "lsa-128", "lsa-256"]
    corpus = load_corpus(ROOT / "data/demo_corpus")
    qs = [q for f in ("questions.json", "heldout_questions.json", "test_questions.json")
          for q in load_questions(ROOT / "data/eval" / f)]
    qs = [q for q in qs if q["gold"] and q["cat"] not in ("exact_ref", "ambiguous_ref")]  # lookups are solved by the planner
    retrievers = {"dense": (True, False), "BM25": (False, True), "hybrid (RRF)": (True, True)}
    cache, rows, md = {}, [], [f"# Retrieval ablation (n={len(qs)} answerable, non-lookup questions; planner and gate off)\n",
                               "| Chunking | Embedder | Retriever | Recall@5 | Ctx precision | MRR | Fact coverage |", "|---|---|---|---|---|---|---|"]
    for chunking in ("fixed", "sentence", "parent"):
        for emb in embedders:
            for rname, (d, s) in retrievers.items():
                if not d and emb != embedders[0]:
                    continue  # BM25 does not depend on the embedder
                cfg = Config(f"{chunking}/{emb}/{rname}", chunking=chunking, embedder=emb, dense=d, sparse=s,
                             planner=False, gate=False, generator="naive")
                _, agg, _ = evaluate(build_system(corpus, cfg, cache), qs)
                label = "n/a" if not d else emb
                rows.append({"chunking": chunking, "embedder": label, "retriever": rname, **{k: agg[k] for k in ("recall", "ctx_precision", "mrr", "fact_coverage")}})
                md.append(f"| {chunking} | {label} | {rname} | {agg['recall']:.0%} | {agg['ctx_precision']:.0%} | {agg['mrr']:.2f} | {agg['fact_coverage']:.0%} |")
    (ROOT / "results/ablation.json").write_text(json.dumps(rows, indent=1, default=float))
    (ROOT / "results/ABLATION.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
