"""Evaluate the architecture ladder on every question set and write results/ (JSON + Markdown)."""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from legalrag import PRESETS, build_system, load_corpus  # noqa: E402
from legalrag.evaluate import evaluate, fmt, load_questions  # noqa: E402

SETS = [
    ("dev", "questions.json", "Development set: written together with the glossary, so optimistic."),
    ("heldout", "heldout_questions.json", "Held-out v1: used to fix the evidence gate, so also partly tuned."),
    ("heldout2", "heldout2_questions.json", "Held-out v2: the first real-corpus blind set, already seen once; informed the real-corpus gate fix, so partly tuned."),
    ("test", "test_questions.json", "Blind test: written after the system was frozen, run once. Headline numbers."),
]
COLS = [("recall", "Ctx recall@5"), ("ctx_precision", "Ctx precision"), ("fact_coverage", "Fact coverage"),
        ("citation_precision", "Citation precision"), ("faithfulness", "Faithfulness"),
        ("false_refusal", "False refusals"), ("oos_abstain", "OOS abstained"), ("unsupported_answer_rate", "Unsupported answers")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data/corpus"))
    ap.add_argument("--eval", default="data/eval_real")
    ap.add_argument("--embedder", default="lsa-128")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    corpus, cache, out = load_corpus(args.corpus), {}, Path(args.out)
    out.mkdir(exist_ok=True)
    md = [f"# Evaluation report\n\nCorpus: {len(corpus.docs)} documents, {len(corpus)} provisions. Embedder: `{args.embedder}`.\n"]
    full = {}
    for key, fname, note in SETS:
        qs = load_questions(ROOT / args.eval / fname)
        md.append(f"\n## {key}  (n={len(qs)})\n\n_{note}_\n\n| System | " + " | ".join(c for _, c in COLS) + " | ms/query |\n|---|" + "---|" * (len(COLS) + 1))
        full[key] = {}
        for name, cfg in PRESETS.items():
            from dataclasses import replace
            sysm = build_system(corpus, replace(cfg, embedder=args.embedder), cache)
            rows, agg, _ = evaluate(sysm, qs)
            full[key][name] = {"aggregate": agg, "rows": rows}
            md.append(f"| {cfg.name} | " + " | ".join(fmt(agg[k]) for k, _ in COLS) + f" | {agg['latency_ms']:.1f} |")
    (out / "eval_results.json").write_text(json.dumps(full, indent=1, default=float))
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
