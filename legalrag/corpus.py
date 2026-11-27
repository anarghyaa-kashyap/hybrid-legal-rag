"""Corpus loading and provision-level parsing for statutes, circulars and policies.

A *provision* (section / clause / para) is the unit that answers must cite.
Two layouts are understood:

1. Annotated text files (as in data/corpus)::

       @doc_id: ADP-2024
       @title: Acme Data Protection Policy
       @aliases: data protection policy; privacy policy
       @label: Section

       Section 9.2 Notification to the Board
       The Company shall notify ...

2. Gazette-style statute text (e.g. the official DPDP Act 2023 PDF)::

       4. Grounds for processing personal data.–– (1) A person may ...
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HEADER_RE = re.compile(r"^@(\w+):\s*(.*)$")
NUM = r"(?:[A-Z]{2}\.[A-Z]{2}\.[SO]\d*|P\d+\.\d+|\d+(?:\.\d+)*(?:\([a-z0-9]+\))*)"
LABELS = r"(?:Section|Clause|Para|Paragraph|Article|Rule|Regulation|Standard|Objective|Box Item|Item|Schedule item)"
PROV_RE = re.compile(rf"^({LABELS})\s+({NUM})\.?\s+(.*\S)\s*$")
PAGE_RE = re.compile(r"\s+@p(\d+)\s*$")
BARE_LABELS = {"Section", "Clause", "Para", "Paragraph", "Article", "Rule", "Regulation"}
# "4. Grounds for processing personal data.–– (1) ..."  (Gazette layout)
STATUTE_RE = re.compile(r"^(\d{1,3})\.\s+([A-Z][^.\n–—]{2,140}?)\.\s*[–—-]{1,3}\s*(.*)$")


@dataclass
class Provision:
    uid: str
    doc_id: str
    doc_title: str
    label: str
    number: str
    title: str
    text: str
    page: int = 0

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}"

    @property
    def display(self) -> str:
        return f"{self.doc_id} {self.label} {self.number}"


@dataclass
class DocInfo:
    doc_id: str
    title: str
    doc_type: str = "document"
    label: str = "Section"
    aliases: list[str] = field(default_factory=list)


class Corpus:
    def __init__(self) -> None:
        self.docs: dict[str, DocInfo] = {}
        self.provisions: list[Provision] = []

    # ------------------------------------------------------------------ build
    def add(self, doc: DocInfo, provisions: list[Provision]) -> None:
        self.docs[doc.doc_id] = doc
        self.provisions.extend(provisions)

    # ----------------------------------------------------------------- lookup
    def get(self, uid: str) -> Provision:
        return self._by_uid[uid]

    @property
    def _by_uid(self) -> dict[str, Provision]:
        return {p.uid: p for p in self.provisions}

    def by_number(self, number: str, doc_id: str | None = None) -> list[Provision]:
        return [
            p for p in self.provisions
            if p.number == number and (doc_id is None or p.doc_id == doc_id)
        ]

    def alias_map(self) -> dict[str, str]:
        """lower-case alias -> doc_id (longest aliases are matched first by callers)."""
        m: dict[str, str] = {}
        for d in self.docs.values():
            for a in [d.doc_id, d.title, *d.aliases]:
                a = a.strip().lower()
                if a:
                    m[a] = d.doc_id
                    m[a.replace("/", "-")] = d.doc_id
        return m

    def __len__(self) -> int:
        return len(self.provisions)


def _make_uid(doc_id: str, number: str, label: str = "Section") -> str:
    """Plain section-like labels share the `§` form; other labels are spelled out to stay unique."""
    return f"{doc_id} §{number}" if label in BARE_LABELS else f"{doc_id} {label} {number}"


def parse_document(text: str, default_id: str) -> tuple[DocInfo, list[Provision]]:
    meta: dict[str, str] = {}
    cur: dict | None = None
    raw: list[dict] = []
    for line in text.splitlines():
        line = line.rstrip()
        h = HEADER_RE.match(line)
        if h and cur is None:
            meta[h.group(1).lower()] = h.group(2).strip()
            continue
        m = PROV_RE.match(line)
        if m:
            title, page = m.group(3), 0
            pm = PAGE_RE.search(title)
            if pm:
                page, title = int(pm.group(1)), PAGE_RE.sub("", title)
            cur = {"label": m.group(1), "number": m.group(2), "title": title, "body": [], "page": page}
            raw.append(cur)
            continue
        s = STATUTE_RE.match(line.strip())
        if s and len(line) < 4000:
            cur = {"label": meta.get("label", "Section"), "number": s.group(1),
                   "title": s.group(2).strip(), "body": [s.group(3)] if s.group(3) else [], "page": 0}
            raw.append(cur)
            continue
        if cur is not None and line.strip():
            cur["body"].append(line.strip())

    doc_id = meta.get("doc_id", default_id)
    info = DocInfo(
        doc_id=doc_id,
        title=meta.get("title", doc_id),
        doc_type=meta.get("type", "document"),
        label=meta.get("label", "Section"),
        aliases=[a.strip() for a in meta.get("aliases", "").split(";") if a.strip()],
    )
    provs = []
    seen: set[str] = set()
    for r in raw:
        body = " ".join(r["body"]).strip()
        if not body:  # heading-only line
            continue
        uid = _make_uid(doc_id, r["number"], r["label"])
        if uid in seen:  # repeated number (e.g. page header artefact): keep first
            continue
        seen.add(uid)
        provs.append(Provision(uid, doc_id, info.title, r["label"], r["number"], r["title"], body, r["page"]))
    return info, provs


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        body = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
        # optional sidecar "<file>.pdf.meta" holds the @doc_id/@title/@aliases/@label header lines
        meta = path.with_suffix(path.suffix + ".meta")
        return (meta.read_text(encoding="utf-8").strip() + "\n\n" if meta.exists() else "") + body
    return path.read_text(encoding="utf-8")


def load_corpus(folder: str | Path) -> Corpus:
    corpus = Corpus()
    folder = Path(folder)
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        info, provs = parse_document(_read(path), default_id=path.stem)
        if provs:
            corpus.add(info, provs)
    if not corpus.provisions:
        raise ValueError(f"No provisions could be parsed from {folder}")
    return corpus
