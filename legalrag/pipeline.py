"""End-to-end RAG system with feature flags so every architectural decision can be ablated."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .chunking import Chunk, make_chunks
from .corpus import Corpus
from .embeddings import make_embedder
from .generate import CitedGenerator, Citation, Context, GenResult, LLMGenerator, NaiveGenerator
from .index import DenseIndex, SparseIndex, TermStats, rrf
from .rewrite import QueryPlan, QueryPlanner, SubQuery
from .text import analyze, analyze, split_sentences


@dataclass(frozen=True)
class Config:
    name: str = "full"
    chunking: str = "parent"       # fixed | sentence | parent
    embedder: str = "lsa-128"
    dense: bool = True
    sparse: bool = True
    planner: bool = True           # rewriting, decomposition, identifier resolution
    gate: bool = True              # abstain when evidence is insufficient
    generator: str = "cited"       # cited | naive | llm
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60
    ref_weight: float = 3.0
    min_support: float = 0.4


PRESETS: dict[str, Config] = {
    "naive": Config("naive baseline", chunking="fixed", sparse=False, planner=False, gate=False, generator="naive"),
    "parent_dense": Config("+ parent-document chunking", sparse=False, planner=False, gate=False, generator="naive"),
    "hybrid": Config("+ hybrid BM25/RRF", planner=False, gate=False, generator="naive"),
    "hybrid_plan": Config("+ query planning", gate=False, generator="naive"),
    "full": Config("+ cited generation & abstention"),
}


@dataclass
class Hit:
    uid: str
    display: str
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    ref_match: bool = False


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    abstained: bool
    reason: str
    hits: list[Hit]
    plan: QueryPlan
    timings_ms: dict[str, float]
    system: str
    support: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def latency_ms(self) -> float:
        return sum(self.timings_ms.values())

    @property
    def cited_uids(self) -> list[str]:
        out: list[str] = []
        for c in self.citations:
            if c.uid not in out:
                out.append(c.uid)
        return out


class IndexBundle:
    """Chunks + dense index + sparse index for one (chunking, embedder) choice."""

    def __init__(self, corpus: Corpus, chunking: str, embedder_spec: str) -> None:
        self.corpus, self.chunking, self.embedder_spec = corpus, chunking, embedder_spec
        self.chunks: list[Chunk] = make_chunks(corpus, chunking)
        texts = [c.text for c in self.chunks]
        self.embedder = make_embedder(embedder_spec).fit(texts)
        self.dense = DenseIndex(self.embedder.encode(texts))
        self.sparse = SparseIndex([analyze(t) for t in texts])
        self.prov = {p.uid: p for p in corpus.provisions}
        self.stats = TermStats([f"{p.title}. {s}" for p in corpus.provisions for s in split_sentences(p.text)])
        self.prov_tokens = {p.uid: set(analyze(f"{p.title} {p.text}")) for p in corpus.provisions}


class RAGSystem:
    def __init__(self, bundle: IndexBundle, config: Config, llm=None) -> None:
        assert bundle.chunking == config.chunking and bundle.embedder_spec == config.embedder
        self.b, self.cfg, self.corpus = bundle, config, bundle.corpus
        self.planner = QueryPlanner(bundle.corpus.alias_map())
        self.cited = CitedGenerator(bundle.stats, bundle.prov_tokens, min_support=config.min_support)
        self.cited.known_terms = {t for d in self.corpus.docs for t in analyze(str(d if isinstance(d,str) else getattr(d,'doc_id',d)))} | {'act','sebi','framework','circular'}
        self.llm = LLMGenerator(llm) if llm is not None else None

    # ---------------------------------------------------------------- retrieval
    def _parents(self, ranked: list[tuple[int, float]]) -> list[str]:
        seen, out = set(), []
        for cid, _ in ranked:
            uid = self.b.chunks[cid].parent_uid
            if uid not in seen:
                seen.add(uid)
                out.append(uid)
        return out

    def _resolve_refs(self, plan: QueryPlan) -> tuple[list[str], list[str]]:
        """Map explicit references to provisions. "8.5" falls back to provision "8" (sub-clause (5))."""
        uids, missing = [], []
        self._subclause: dict[str, str] = {}
        for r in plan.refs:
            found, num = self.corpus.by_number(r.number, r.doc_id), r.number
            while not found and "." in num and num[0].isdigit():
                num, tail = num.rsplit(".", 1)
                found = self.corpus.by_number(num, r.doc_id)
                if found:
                    for p in found:
                        self._subclause[p.uid] = tail
            if not found:
                missing.append(r.number + (f" in {r.doc_id}" if r.doc_id else ""))
            for p in found:
                if p.uid not in uids:
                    uids.append(p.uid)
        return uids, missing

    def retrieve(self, plan: QueryPlan) -> tuple[list[Hit], list[str], dict[str, list[int]], list[list[str]]]:
        cfg = self.cfg
        ref_uids, missing = self._resolve_refs(plan) if cfg.planner else ([], [])
        per_sub: list[list[tuple[str, float]]] = []
        d_rank: dict[str, int] = {}
        s_rank: dict[str, int] = {}
        chunk_ids: dict[str, list[int]] = {}
        for sub in plan.subqueries:
            q = sub.expanded if cfg.planner else sub.text
            lists, weights = [], []
            if cfg.dense:
                hits = self.b.dense.search(self.b.embedder.encode([q]), cfg.candidates)
                par = self._parents(hits)
                lists.append(par); weights.append(1.0)
                for r, u in enumerate(par, 1):
                    d_rank[u] = min(d_rank.get(u, 99), r)
                for cid, _ in hits:
                    chunk_ids.setdefault(self.b.chunks[cid].parent_uid, []).append(cid)
            if cfg.sparse:
                hits = self.b.sparse.search(analyze(q), cfg.candidates)
                par = self._parents(hits)
                lists.append(par); weights.append(1.0)
                for r, u in enumerate(par, 1):
                    s_rank[u] = min(s_rank.get(u, 99), r)
                for cid, _ in hits:
                    chunk_ids.setdefault(self.b.chunks[cid].parent_uid, []).append(cid)
            if ref_uids:
                lists.append(ref_uids); weights.append(cfg.ref_weight)
            per_sub.append(rrf(lists, weights, cfg.rrf_k))

        # interleave sub-question result lists so each sub-question is represented
        merged: list[tuple[str, float]] = []
        seen: set[str] = set()
        depth = max((len(x) for x in per_sub), default=0)
        for i in range(depth):
            for lst in per_sub:
                if i < len(lst) and lst[i][0] not in seen:
                    seen.add(lst[i][0]); merged.append(lst[i])
        if ref_uids:  # explicit references always lead
            merged = [m for m in merged if m[0] in ref_uids] + [m for m in merged if m[0] not in ref_uids]
        hits_out = []
        for uid, score in merged[: max(cfg.top_k, len(ref_uids))]:
            hits_out.append(Hit(uid, self.b.prov[uid].display, score, d_rank.get(uid), s_rank.get(uid), uid in ref_uids))
        sub_tops = [[u for u, _ in lst[:3]] for lst in per_sub]
        return hits_out, missing, chunk_ids, sub_tops

    def _contexts(self, hits: list[Hit], chunk_ids: dict[str, list[int]]) -> list[Context]:
        ctxs = []
        for rank, h in enumerate(hits):
            p = self.b.prov[h.uid]
            sub = getattr(self, "_subclause", {}).get(h.uid)
            if sub and h.ref_match:  # "section 8(5)": quote just sub-clause (5) when it can be located
                m = re.search(rf"\({sub}\)\s.*?(?=\(\d+\)\s|$)", p.text, re.S)
                text = m.group(0) if m else p.text
            elif self.cfg.chunking == "parent" or h.ref_match or not chunk_ids.get(h.uid):
                text = p.text
            else:  # child chunk text only: no parent expansion
                seen, parts = set(), []
                for cid in chunk_ids[h.uid]:
                    if cid not in seen:
                        seen.add(cid); parts.append(self.b.chunks[cid].body)
                text = " ".join(parts[:2])
            ctxs.append(Context(p.uid, p.display, p.title, text, rank, pinned=h.ref_match and self.cfg.gate))
        return ctxs

    # ------------------------------------------------------------------- answer
    def answer(self, question: str) -> Answer:
        cfg, t = self.cfg, {}
        t0 = time.perf_counter()
        if cfg.planner:
            plan = self.planner.plan(question)
        else:
            plan = QueryPlan(question, question, [], [], [SubQuery(question, question)])
        t["plan"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        hits, missing, chunk_ids, sub_tops = self.retrieve(plan)
        t["retrieve"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        contexts = self._contexts(hits, chunk_ids)
        notes: list[str] = []
        if cfg.gate and plan.needs_clarification:
            res = GenResult(abstained=True, reason="The question is too vague to search. "
                            "Please name the topic (e.g. breach notification, retention, encryption) or a provision number.")
        elif cfg.gate and missing and not any(h.ref_match for h in hits):
            res = GenResult(abstained=True, reason="No provision numbered " + ", ".join(missing) +
                            " exists in the indexed documents.")
        elif cfg.generator == "naive":
            res = NaiveGenerator().generate(question, contexts)
        else:
            res = self.cited.generate(plan, contexts, sub_tops)
            if cfg.generator == "llm" and not res.abstained and self.llm is not None:
                res = self.llm.generate(question, contexts)  # evidence gate passed; LLM + verifier
        if res.unsupported and not res.abstained:
            notes.append("No supporting provision found for: " + "; ".join(res.unsupported))
        ref_ambiguous = [r.number for r in plan.refs if r.doc_id is None and len(self.corpus.by_number(r.number)) > 1]
        if ref_ambiguous:
            notes.append(f"Provision number(s) {', '.join(ref_ambiguous)} exist in more than one document; "
                         "all matches are shown. Name the document to narrow it down.")
        t["generate"] = (time.perf_counter() - t0) * 1e3

        text = res.text if not res.abstained else (
            "I can't answer this from the indexed provisions. " + res.reason)
        return Answer(question, text, [] if res.abstained else res.citations, res.abstained, res.reason,
                      hits, plan, t, cfg.name, res.support, notes)


def build_system(corpus: Corpus, config: Config | str = "full", cache: dict | None = None, llm=None) -> RAGSystem:
    cfg = PRESETS[config] if isinstance(config, str) else config
    cache = cache if cache is not None else {}
    key = (cfg.chunking, cfg.embedder)
    if key not in cache:
        cache[key] = IndexBundle(corpus, cfg.chunking, cfg.embedder)
    return RAGSystem(cache[key], cfg, llm=llm)
