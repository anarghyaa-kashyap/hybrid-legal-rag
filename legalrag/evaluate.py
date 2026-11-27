"""Evaluation harness: retrieval quality, citation quality, groundedness, abstention, latency.

All metrics are computed deterministically from the system output and a hand-annotated
question set (gold provisions + key facts). They are lexical stand-ins for RAGAS-style
LLM-judged metrics; see README for how to add a RAGAS run on top.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .generate import sentence_support
from .pipeline import Answer, RAGSystem


def load_questions(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def context_precision(retrieved: list[str], gold: set[str]) -> float:
    """Rank-aware precision (RAGAS 'context precision' definition): mean of precision@i over relevant ranks."""
    hits, acc = 0, 0.0
    for i, uid in enumerate(retrieved, 1):
        if uid in gold:
            hits += 1
            acc += hits / i
    return acc / max(1, min(len(gold), hits)) if hits else 0.0


def score_one(q: dict, a: Answer, prov_text: dict[str, str]) -> dict:
    gold = set(q["gold"])
    retrieved = [h.uid for h in a.hits]
    oos = not gold
    row = {"id": q["id"], "cat": q["cat"], "oos": oos, "abstained": a.abstained, "latency_ms": a.latency_ms,
           "cited": a.cited_uids}
    if oos:
        row["correct_abstain"] = float(a.abstained)
        row["unsupported"] = float(not a.abstained)  # answering an unanswerable question
        return row
    row["recall"] = len(gold & set(retrieved)) / len(gold)
    row["ctx_precision"] = context_precision(retrieved, gold)
    row["mrr"] = next((1 / i for i, u in enumerate(retrieved, 1) if u in gold), 0.0)
    text = a.text.lower()
    row["fact_coverage"] = 0.0 if a.abstained else sum(f.lower() in text for f in q["facts"]) / len(q["facts"])
    if not a.abstained and a.citations:
        cited = set(a.cited_uids)
        row["citation_precision"] = len(cited & gold) / len(cited)
        row["citation_recall"] = len(cited & gold) / len(gold)
        row["unsupported"] = float(not (cited & gold))  # answered, but cites no gold provision
        sup = [sentence_support(c.sentence, prov_text.get(c.uid, "")) >= 0.7 for c in a.citations]
        row["faithfulness"] = float(np.mean(sup))
    else:
        row["citation_recall"] = 0.0
    row["false_refusal"] = float(a.abstained)
    return row


def _mean(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if key in r]
    return float(np.mean(v)) if v else None


def _ci(rows: list[dict], key: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    v = np.array([r[key] for r in rows if key in r], dtype=float)
    if len(v) < 3:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


METRICS = ["recall", "ctx_precision", "mrr", "fact_coverage", "citation_precision", "citation_recall",
           "faithfulness", "false_refusal"]


def aggregate(rows: list[dict]) -> dict:
    ans = [r for r in rows if not r["oos"]]
    oos = [r for r in rows if r["oos"]]
    out: dict = {"n_answerable": len(ans), "n_oos": len(oos)}
    for m in METRICS:
        out[m] = _mean(ans, m)
    out["recall_ci"] = _ci(ans, "recall")
    out["fact_coverage_ci"] = _ci(ans, "fact_coverage")
    out["oos_abstain"] = _mean(oos, "correct_abstain")
    answered = [r for r in rows if not r["abstained"]]
    out["unsupported_answer_rate"] = float(np.mean([r["unsupported"] for r in answered])) if answered else 0.0
    out["n_answered"] = len(answered)
    out["latency_ms"] = float(np.mean([r["latency_ms"] for r in rows]))
    return out


def evaluate(system: RAGSystem, questions: list[dict]) -> tuple[list[dict], dict, list[Answer]]:
    prov_text = {p.uid: f"{p.title}. {p.text}" for p in system.corpus.provisions}
    answers = [system.answer(q["q"]) for q in questions]
    rows = [score_one(q, a, prov_text) for q, a in zip(questions, answers)]
    return rows, aggregate(rows), answers


def fmt(x, pct: bool = True) -> str:
    if x is None:
        return "–"
    return f"{100 * x:.0f}%" if pct else f"{x:.1f}"
