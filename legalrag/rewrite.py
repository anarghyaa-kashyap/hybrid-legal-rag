"""Query planning / rewriting, applied before retrieval.

Rule-based by default so it is deterministic and runs offline; an LLM rewriter can be
supplied with `QueryPlanner(llm_rewrite=callable)` and is applied *before* the rules.

Steps
  1. normalise  - expand abbreviations, canonicalise identifiers ("sec 9(2)" -> "section 9.2")
  2. resolve    - extract explicit provision references and the document they point at
  3. decompose  - split compound questions into sub-questions retrieved independently
  4. expand     - add domain synonyms ("leak" -> breach) per query term, kept as OR-groups
                  so that later evidence checks can ask "is every concept covered?"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import analyze, stem

ABBREVIATIONS = {
    r"\bdpo\b": "data protection officer",
    r"\bmfa\b": "multi-factor authentication",
    r"\b2fa\b": "multi-factor authentication",
    r"\bkyc\b": "kyc know your customer",
    r"\bsoc\b": "security operations centre",
    r"\bdpia\b": "data protection impact assessment",
    r"\bsdf\b": "significant data fiduciary",
    r"\bsec\.?(?=\s*\d)": "section",
    r"§\s*": "section ",
}

# trigger word -> synonyms that the corpus language might use instead
GLOSSARY: dict[str, list[str]] = {
    # real-corpus vocabulary (DPDP Act / SEBI CSCRF / SEBI Cloud Framework)
    "time": ["period", "prescribed"], "reported": ["intimation", "notify"], "report": ["intimation", "notify"],
    "stay": ["reside", "legal boundaries"], "localization": ["reside", "legal boundaries"],
    "localisation": ["reside", "legal boundaries"], "abroad": ["outside india", "transfer"],
    "overseas": ["outside india", "transfer"], "cloud": ["CSP"], "vendor": ["CSP", "third-party service provider"],
    "supplier": ["third-party service provider"], "audit": ["inspection"], "inspect": ["audit", "inspection"],
    "keys": ["cryptographic keys", "BYOK"], "encrypt": ["encryption"], "exit": ["expunge", "exit strategy"],
    "transition": ["transition period"], "empanelled": ["empaneled"], "approved": ["empaneled"],
    "leak": ["breach", "incident"], "leakage": ["breach"], "hack": ["breach", "incident"],
    "kid": ["child"], "minor": ["child"], "teenager": ["child"],
    "keep": ["retain", "retention"], "hold": ["retain", "retention"], "store": ["retain", "stored"],
    "retention": ["retain"], "retain": ["retention"],
    "delete": ["erase", "erasure"], "remove": ["erase", "erasure"], "erase": ["erasure", "delete"],
    "opt": ["withdraw", "withdrawal"], "unsubscribe": ["withdraw", "withdrawal"],
    "tell": ["notify", "inform", "intimation"], "notify": ["inform", "notification"],
    "inform": ["notify"], "told": ["notify", "inform"],
    "people": ["data principal", "individual"], "person": ["data principal", "individual"],
    "customer": ["client", "data principal"], "client": ["customer"],
    "ad": ["advertising"], "advert": ["advertising"], "advertisement": ["advertising"],
    "stolen": ["lost", "loss"], "laptop": ["device", "endpoint"], "phone": ["device", "endpoint"],
    "abroad": ["outside india", "cross-border", "transfer"], "overseas": ["outside india", "transfer"],
    "foreign": ["outside india", "transfer"], "move": ["transfer"],
    "server": ["stored", "systems"], "lapse": ["expire"], "expire": ["lapse"],
    "change": ["rotate", "rotated"], "rotate": ["change"],
    "grievance": ["complaint"], "complaint": ["grievance"],
    "respond": ["resolve", "acknowledge", "resolved"], "reply": ["acknowledge", "resolve"],
    "vendor": ["service provider", "third-party"], "supplier": ["vendor", "service provider"],
    "fine": ["penalty"], "penalty": ["penalties", "monetary penalty"],
    "serious": ["critical", "s1"], "closed": ["closure"], "close": ["closure"],
    "boss": ["managing director"], "fired": ["terminated", "termination"],
}

# words that carry no domain content in a question
GENERIC = {
    "what", "which", "who", "when", "how", "where", "why", "many", "much", "long", "soon", "often",
    "quickly", "say", "says", "require", "required", "requirement", "requirements", "provide",
    "provides", "allowed", "need", "needs", "must", "shall", "should", "can", "could", "would",
    "company", "acme", "policy", "circular", "section", "clause", "para", "paragraph", "article",
    "explain", "tell", "read", "describe", "rule", "rules", "minimum", "deadline", "time", "regarding",
    "please", "kind", "type", "mean", "means", "get", "make", "use", "used", "show", "give", "do",
    "does", "someone", "anyone", "everyone", "thing", "things", "ever", "also", "within", "week",
}
GENERIC_STEMS = {stem(w) for w in GENERIC}

REF_RE = re.compile(
    r"(?:section|clause|para(?:graph)?|article|rule|regulation)\s*(\d+(?:\.\d+)*(?:\([a-z0-9]+\))?)", re.I
)
CODE_RE = re.compile(r"\b([A-Z]{2}\.[A-Z]{2}\.[SO]\d*)\b", re.I)       # CSCRF standard codes: PR.AA.S5
PRINCIPLE_RE = re.compile(r"\bprinciple\s*(\d+\.\d+)\b", re.I)          # cloud framework items: principle 6.3
SPLIT_RE = re.compile(
    r"\s*(?:\?\s+|;\s+|,?\s+(?:and|as well as|plus)\s+)(?=(?:how|what|when|who|which|where|is|are|do|does|can|must|should|will)\b)",
    re.I,
)


@dataclass
class Ref:
    number: str
    doc_id: str | None


@dataclass
class SubQuery:
    text: str                       # normalised sub-question
    expanded: str                   # text + synonyms (used for retrieval)
    groups: list[set[str]] = field(default_factory=list)  # concept OR-groups (stems)


@dataclass
class QueryPlan:
    original: str
    normalized: str
    refs: list[Ref]
    doc_hints: list[str]
    subqueries: list[SubQuery]
    notes: list[str] = field(default_factory=list)
    needs_clarification: bool = False


class QueryPlanner:
    def __init__(self, alias_map: dict[str, str], llm_rewrite=None) -> None:
        self.aliases = dict(sorted(alias_map.items(), key=lambda kv: -len(kv[0])))
        self.llm_rewrite = llm_rewrite

    # ------------------------------------------------------------------ steps
    def normalise(self, q: str) -> str:
        q = q.strip()
        for pat, repl in ABBREVIATIONS.items():
            q = re.sub(pat, repl, q, flags=re.I)
        q = re.sub(r"(\d+)\((\d+)\)", r"\1.\2", q)  # 9(2) -> 9.2
        return re.sub(r"\s+", " ", q)

    def _doc_hints(self, q: str) -> list[str]:
        ql = q.lower()
        qd = ql.replace("/", "-")
        found: list[str] = []
        for alias, doc_id in self.aliases.items():
            if (alias in ql or alias in qd) and doc_id not in found:
                found.append(doc_id)
        return found

    def _refs(self, q: str, hints: list[str]) -> list[Ref]:
        nums = []
        for m in REF_RE.finditer(q):
            n = re.sub(r"\((\d+)\)", r".\1", m.group(1))
            if n not in nums:
                nums.append(n)
        for m in CODE_RE.finditer(q):
            n = m.group(1).upper()
            if n not in nums:
                nums.append(n)
        for m in PRINCIPLE_RE.finditer(q):
            n = "P" + m.group(1)
            if n not in nums:
                nums.append(n)
        doc = hints[0] if len(hints) == 1 else None
        return [Ref(n, doc) for n in nums]

    def _decompose(self, q: str) -> list[str]:
        parts = [p.strip(" ?.") for p in SPLIT_RE.split(q) if p and p.strip(" ?.")]
        return [p + "?" for p in parts] if len(parts) > 1 else [q]

    def _expand(self, text: str) -> SubQuery:
        groups: list[set[str]] = []
        extra: list[str] = []
        for tok in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower()):
            st = stem(tok)
            if st in GENERIC_STEMS or tok in GENERIC or len(tok) < 2:
                continue
            if analyze(tok) == []:
                continue
            g = {st}
            for syn in GLOSSARY.get(tok, GLOSSARY.get(st, [])):
                g.update(analyze(syn))
                extra.append(syn)
            groups.append(g)
        return SubQuery(text=text, expanded=(text + " " + " ".join(extra)).strip(), groups=groups)

    # ------------------------------------------------------------------- plan
    def plan(self, question: str) -> QueryPlan:
        notes: list[str] = []
        q = question
        if self.llm_rewrite is not None:
            try:
                q2 = self.llm_rewrite(question)
                if q2 and q2 != question:
                    notes.append(f"LLM rewrite: {q2}")
                    q = q2
            except Exception as e:  # rewriting must never break answering
                notes.append(f"LLM rewrite failed ({type(e).__name__}); used rules only")
        norm = self.normalise(q)
        if norm != question.strip():
            notes.append(f"normalised: {norm}")
        hints = self._doc_hints(norm)
        refs = self._refs(norm, hints)
        if refs:
            notes.append("explicit reference(s): " + ", ".join(
                f"{r.number}" + (f" in {r.doc_id}" if r.doc_id else " (document not specified)") for r in refs))
        elif hints:
            notes.append("document hint(s): " + ", ".join(hints))
        subs = [self._expand(s) for s in self._decompose(norm)]
        if len(subs) > 1 and any(len(s.groups) < 2 for s in subs):
            # a fragment such as "how fast?" is a modifier, too thin to retrieve on its own: do not split
            subs = [self._expand(norm)]
            notes.append("not decomposed (a fragment had fewer than two concepts)")
        if len(subs) > 1:
            notes.append(f"decomposed into {len(subs)} sub-questions")
        added = [s.expanded[len(s.text):].strip() for s in subs if s.expanded != s.text]
        if added:
            notes.append("expanded with: " + "; ".join(a for a in added if a))
        content = sum(len(s.groups) for s in subs)
        return QueryPlan(question, norm, refs, hints, subs, notes,
                         needs_clarification=(content == 0 and not refs))
