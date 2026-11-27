"""Answer generation with enforced, verifiable citations.

CitedGenerator   extractive and deterministic: every sentence in the answer is copied from a
                 retrieved provision and carries that provision's citation. If the retrieved
                 evidence does not cover the question's concepts it abstains instead of
                 answering. This is the offline default.
LLMGenerator     optional: an LLM writes the answer under a "cite or abstain" prompt, then a
                 verifier drops any sentence whose citation is missing, not among the retrieved
                 provisions, or not lexically supported by the cited text.
NaiveGenerator   baseline: best-overlap sentence from each of the top-3 chunks; never abstains.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .index import TermStats
from .rewrite import QueryPlan
from .text import stem, analyze, split_sentences


@dataclass
class Context:
    uid: str
    display: str
    title: str
    text: str            # what the generator may use (full provision, or matched chunk text)
    rank: int
    pinned: bool = False


@dataclass
class Citation:
    uid: str
    display: str
    sentence: str


@dataclass
class GenResult:
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    support: float = 0.0
    unsupported: list[str] = field(default_factory=list)  # sub-questions with no evidence

    @property
    def text(self) -> str:
        return "\n".join(f"- {c.sentence} [{c.display}]" for c in self.citations)


def _group_weight(group: set[str], ts: TermStats) -> float:
    return min(ts.idf(t) for t in group)


class CitedGenerator:
    """Evidence gate + sentence extraction.

    Gate: a sub-question is *supported* when the best of its top-3 retrieved provisions
    contains >= `min_support` of the question's concept groups (a concept is covered if the
    term or any glossary synonym occurs in the provision title/text). Out-of-scope questions
    leave most concepts uncovered ("maternity", "HIPAA", "dress code" appear nowhere).
    """

    def __init__(self, ts: TermStats, prov_tokens: dict[str, set[str]], min_support: float = 0.4,
                 max_sentences: int = 3, extra_doc_ratio: float = 0.8, max_unseen: int = 2) -> None:
        self.max_unseen = max_unseen
        self.known_terms: set[str] = set()
        self.acronyms: set[str] = set()
        self.ts, self.prov_tokens, self.min_support = ts, prov_tokens, min_support
        self.max_sentences, self.extra_doc_ratio = max_sentences, extra_doc_ratio

    def coverage(self, groups: list[set[str]], uid: str) -> float:
        toks = self.prov_tokens.get(uid, set())
        return sum(bool(g & toks) for g in groups) / len(groups) if groups else 0.0

    def generate(self, plan: QueryPlan, contexts: list[Context], sub_tops: list[list[str]] | None = None) -> GenResult:
        res = GenResult()
        pinned = [c for c in contexts if c.pinned]
        if pinned:  # the user asked for a specific provision: quote it in full
            for c in pinned:
                for s in split_sentences(c.text)[:8]:
                    res.citations.append(Citation(c.uid, c.display, s))
            res.support = 1.0
            return res

        sub_tops = sub_tops or [[c.uid for c in contexts[:3]] for _ in plan.subqueries]
        supports = []
        for sub, tops in zip(plan.subqueries, sub_tops):
            support = max((self.coverage(sub.groups, u) for u in tops[:3]), default=0.0)
            self.acronyms = {stem(w.lower()) for w in re.findall(r"\b[A-Z]{3,}\b", sub.text)}
            if self._foreign(sub.groups):
                support = 0.0
            picked = self._pick(sub.groups, contexts) if support >= self.min_support else []
            supports.append(support if picked else 0.0)
            if not picked:
                res.unsupported.append(sub.text)
                continue
            for c in picked:
                if not any(x.uid == c.uid and x.sentence == c.sentence for x in res.citations):
                    res.citations.append(c)
        res.support = sum(supports) / len(supports) if supports else 0.0
        if not res.citations:
            res.abstained = True
            res.reason = ("The retrieved provisions cover too little of this question "
                          f"(concept coverage {res.support:.2f} < {self.min_support:.2f}).")
        return res

    def _foreign(self, groups: list[set[str]]) -> bool:
        """Out-of-corpus signal: two or more concepts that occur nowhere in the corpus
        (e.g. 'password', 'social', 'media'). One unseen concept is tolerated because
        ordinary verbs ('stay', 'reset') are often absent from legal text."""
        unseen = 0
        for g in groups:
            if any(self.ts.seen(t) or t in self.known_terms for t in g):
                continue
            # an unseen all-caps acronym in the question (GDPR, HIPAA, KYC) is a strong signal
            unseen += 2 if any(t in self.acronyms for t in g) else 1
        return unseen >= self.max_unseen or (bool(groups) and unseen / len(groups) >= 0.5)

    def _pick(self, groups: list[set[str]], contexts: list[Context]) -> list[Citation]:
        weights = [_group_weight(g, self.ts) for g in groups]
        total = sum(weights) or 1.0
        cands = []
        for c in contexts:
            title_toks = set(analyze(c.title))
            for s in split_sentences(c.text):
                cands.append((c, s, set(analyze(s)) | title_toks))
        uncovered = set(range(len(groups)))
        chosen: list[tuple[Context, str, set[str]]] = []
        first_cov = 0.0
        while uncovered and len(chosen) < self.max_sentences:
            best, best_gain, best_cov = None, 0.0, 0.0
            for cand in cands:
                if cand in chosen:
                    continue
                cov = sum(weights[i] for i in uncovered if groups[i] & cand[2]) / total
                gain = cov + (0.05 / (1 + cand[0].rank) if cov > 0 else 0.0)
                if gain > best_gain:
                    best, best_gain, best_cov = cand, gain, cov
            if best is None or (chosen and best_cov < 0.12):
                break
            if not chosen:
                first_cov = best_cov
            chosen.append(best)
            uncovered -= {i for i in uncovered if groups[i] & best[2]}
        # compliance answers should surface every document that speaks to the question
        if chosen:
            seen_docs = {c.uid.rsplit(" §", 1)[0] for c, _, _ in chosen}
            for c in contexts[:3]:
                doc = c.uid.rsplit(" §", 1)[0]
                if doc in seen_docs:
                    continue
                opts = [(sum(weights[i] for i, g in enumerate(groups) if g & toks) / total, s, cc)
                        for cc, s, toks in cands if cc is c]
                if opts:
                    cov, s, cc = max(opts, key=lambda o: o[0])
                    if cov >= self.extra_doc_ratio * first_cov:
                        chosen.append((cc, s, set()))
                        seen_docs.add(doc)
        # a short cited provision is quoted whole: an operative sentence is often completed by its neighbour
        out: list[Citation] = []
        for c, s, _ in chosen:
            if len(split_sentences(c.text)) <= 3 and c.uid not in {x.uid for x in out}:
                out.extend(Citation(c.uid, c.display, x) for x in split_sentences(c.text))
            elif c.uid not in {x.uid for x in out}:
                out.append(Citation(c.uid, c.display, s))
        return out


HEADING_RE = re.compile(r"^(Section|Clause|Para|Paragraph|Article)\s+\d+(\.\d+)*\b.{0,120}\.$")


class NaiveGenerator:
    """Baseline: one best-overlap sentence from each of the top-3 retrieved chunks."""

    def generate(self, question: str, contexts: list[Context]) -> GenResult:
        q = set(analyze(question))
        res = GenResult()
        for c in contexts[:3]:
            # a fair baseline would not answer with a bare heading such as "Section 9.2 Notification."
            sents = [s for s in split_sentences(c.text) if not HEADING_RE.match(s)]
            if not sents:
                continue
            best = max(sents, key=lambda s: len(q & set(analyze(s))))
            if not any(x.sentence == best for x in res.citations):
                res.citations.append(Citation(c.uid, c.display, best))
        res.abstained = not res.citations
        return res


# ----------------------------------------------------------------------- LLM path
CITE_RE = re.compile(r"\[([^\[\]]+)\]")

LLM_PROMPT = """You are a compliance assistant. Answer the question using ONLY the provisions below.
Rules:
1. Every sentence of your answer must end with one or more citations in square brackets, copied exactly
   from the provision headers, e.g. [ADP-2024 §9.2].
2. Do not state anything that is not in the provisions. Do not use outside legal knowledge.
3. If the provisions do not answer the question, reply with exactly: NOT_FOUND

PROVISIONS
{context}

QUESTION: {question}
ANSWER:"""


def sentence_support(sentence: str, source: str) -> float:
    """Fraction of the sentence's content tokens that appear in the source text."""
    toks = [t for t in analyze(sentence) if not t.isdigit() or True]
    if not toks:
        return 1.0
    src = set(analyze(source))
    return sum(t in src for t in toks) / len(toks)


class LLMGenerator:
    def __init__(self, llm: Callable[[str], str], min_support: float = 0.6) -> None:
        self.llm, self.min_support = llm, min_support

    def generate(self, question: str, contexts: list[Context]) -> GenResult:
        ctx = "\n\n".join(f"[{c.display}] {c.title}. {c.text}" for c in contexts)
        raw = self.llm(LLM_PROMPT.format(context=ctx, question=question)).strip()
        res = GenResult()
        if "NOT_FOUND" in raw:
            res.abstained, res.reason = True, "The model found no answer in the retrieved provisions."
            return res
        by_display = {c.display: c for c in contexts}
        dropped = 0
        # models usually put the citation AFTER the full stop: split after "]" as well as after ". "
        segments = [x for x in re.split(r"(?<=\])\s+|(?<=[.!?])\s+(?=[A-Z])", raw) if x.strip()]
        for sent in segments:
            cites = [x.strip() for m in CITE_RE.findall(sent) for x in m.split(";")]
            body = CITE_RE.sub("", sent).strip()
            valid = [by_display[x] for x in cites if x in by_display]
            if not body or not valid or not any(sentence_support(body, f"{c.title}. {c.text}") >= self.min_support
                                                for c in valid):
                dropped += 1
                continue
            res.citations.append(Citation(valid[0].uid, ", ".join(c.display for c in valid), body))
        if not res.citations:
            res.abstained = True
            res.reason = "No sentence in the model output survived citation verification."
        res.unsupported = [f"{dropped} unverifiable sentence(s) removed"] if dropped else []
        return res


def anthropic_llm(model: str = "claude-sonnet-5-5", max_tokens: int = 600) -> Callable[[str], str]:
    """Adapter for the Anthropic API (needs `pip install anthropic` and ANTHROPIC_API_KEY)."""
    import anthropic

    client = anthropic.Anthropic()

    def call(prompt: str) -> str:
        msg = client.messages.create(model=model, max_tokens=max_tokens, temperature=0,
                                     messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    return call
