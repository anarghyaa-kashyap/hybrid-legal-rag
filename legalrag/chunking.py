"""Chunking strategies, compared by ablation.

fixed     naive baseline: fixed-size character windows over the whole document,
          ignoring provision boundaries (what a default RAG tutorial does).
sentence  sentence-window chunks inside each provision, each prefixed with its
          provision header (retrieval returns the matched chunk only).
parent    same child chunks as `sentence`, but the *parent provision* is what is
          handed to the generator (parent-document retrieval), so statutory
          context such as the sentence that sets a time limit is not lost.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .corpus import Corpus, Provision
from .text import split_sentences

STRATEGIES = ("fixed", "sentence", "parent")


@dataclass
class Chunk:
    cid: int
    text: str            # text that is embedded / BM25-indexed
    parent_uid: str      # provision the chunk is attributed to
    strategy: str
    body: str = ""       # chunk text without the provision header prefix


def _header(p: Provision) -> str:
    return f"{p.doc_title} [{p.doc_id}] {p.label} {p.number} {p.title}."


def fixed_chunks(corpus: Corpus, size: int = 400, overlap: int = 50) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    chunks: list[Chunk] = []
    for doc_id, info in corpus.docs.items():
        provs = [p for p in corpus.provisions if p.doc_id == doc_id]
        doc_text, spans, pos = "", [], 0
        for p in provs:  # provision text as a plain flowing document, headings inline
            piece = f"{p.label} {p.number} {p.title}. {p.text}\n\n"
            spans.append((pos, pos + len(piece), p.uid))
            doc_text += piece
            pos += len(piece)
        for d in splitter.create_documents([doc_text]):
            start = d.metadata["start_index"]
            uid = next((u for s, e, u in spans if s <= start < e), spans[-1][2])
            chunks.append(Chunk(len(chunks), d.page_content, uid, "fixed", d.page_content))
    return chunks


def sentence_chunks(corpus: Corpus, window: int = 2, stride: int = 1, strategy: str = "sentence") -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in corpus.provisions:
        sents = split_sentences(p.text) or [p.text]
        if len(sents) <= window:
            groups = [sents]
        else:
            groups = [sents[i:i + window] for i in range(0, len(sents) - window + 1, stride)]
        for g in groups:
            chunks.append(Chunk(len(chunks), f"{_header(p)} {' '.join(g)}", p.uid, strategy, ' '.join(g)))
    return chunks


def make_chunks(corpus: Corpus, strategy: str, size: int = 400, overlap: int = 50) -> list[Chunk]:
    if strategy == "fixed":
        return fixed_chunks(corpus, size, overlap)
    if strategy in ("sentence", "parent"):
        return sentence_chunks(corpus, strategy=strategy)
    raise ValueError(f"unknown chunking strategy {strategy!r}; choose from {STRATEGIES}")
