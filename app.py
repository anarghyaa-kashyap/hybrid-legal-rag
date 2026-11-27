"""Streamlit demo: citation-backed legal/regulatory compliance assistant.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import streamlit as st

from legalrag import PRESETS, build_system, load_corpus

ROOT = Path(__file__).parent
CORPUS_DIR = Path(os.environ.get("LEGALRAG_CORPUS", ROOT / "data/corpus"))
EMBEDDER = os.environ.get("LEGALRAG_EMBEDDER", "lsa-128")  # e.g. st:BAAI/bge-small-en-v1.5

EXAMPLES = [
    "What is the maximum penalty for failing to take reasonable security safeguards?",
    "Can a Data Fiduciary track or monitor children?",
    "Where must RE data on the cloud reside?",
    "Which agencies must a cybersecurity incident be notified to under the CSCRF?",
    "What does section 8(6) of the DPDP Act say?",
    "What is the maternity leave policy for employees?",
]

st.set_page_config(page_title="Legal & Regulatory Compliance Assistant", page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Building indexes…")
def get_systems(corpus_dir: str, embedder: str):
    corpus = load_corpus(corpus_dir)
    cache: dict = {}
    systems = {k: build_system(corpus, replace(cfg, embedder=embedder), cache) for k, cfg in PRESETS.items()}
    return corpus, systems


corpus, systems = get_systems(str(CORPUS_DIR), EMBEDDER)

with st.sidebar:
    st.header("Settings")
    mode = st.radio("System", ["Hybrid RAG (full)", "Naive baseline", "Side by side"], index=0)
    st.caption("The baseline is dense-only retrieval over fixed-size chunks with no rewriting, "
               "no evidence check and no abstention.")
    st.divider()
    st.subheader("Corpus")
    for d in corpus.docs.values():
        n = sum(p.doc_id == d.doc_id for p in corpus.provisions)
        st.markdown(f"**{d.doc_id}**  \n{d.title} · {n} provisions")
    st.caption(f"Embedder: `{EMBEDDER}`")

st.title("⚖️ Legal & Regulatory Compliance Assistant")
st.caption("Every statement is quoted from a retrieved provision and carries its citation. "
           "If the provisions don't cover the question, the assistant says so instead of guessing.")

if "q" not in st.session_state:
    st.session_state.q = ""
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex, key=f"ex{i}", use_container_width=True):
        st.session_state.q = ex
question = st.text_input("Ask a compliance question", key="q", placeholder="e.g. How fast must a breach be reported?")


def render(ans, title: str) -> None:
    st.subheader(title)
    if ans.abstained:
        st.warning(ans.text, icon="🛑")
    else:
        st.success("Answer grounded in the provisions below", icon="✅")
        for c in ans.citations:
            st.markdown(f"- {c.sentence}  \n  `{c.display}`")
    for n in ans.notes:
        st.info(n)
    st.caption(f"{ans.latency_ms:.1f} ms · plan {ans.timings_ms['plan']:.1f} · retrieve "
               f"{ans.timings_ms['retrieve']:.1f} · generate {ans.timings_ms['generate']:.1f}")
    with st.expander("Query plan"):
        for n in ans.plan.notes or ["no rewriting applied"]:
            st.write("•", n)
        for s in ans.plan.subqueries:
            st.code(s.expanded, language=None)
    with st.expander(f"Retrieved provisions ({len(ans.hits)})"):
        for r, h in enumerate(ans.hits, 1):
            p = corpus.get(h.uid)
            tag = " · ".join(filter(None, [f"dense #{h.dense_rank}" if h.dense_rank else "", f"BM25 #{h.sparse_rank}" if h.sparse_rank else "",
                                           "exact reference" if h.ref_match else ""]))
            st.markdown(f"**{r}. {h.display}** — {p.title}  \n<small>{tag} · fused score {h.score:.4f}</small>", unsafe_allow_html=True)
            st.write(p.text)


if question.strip():
    if mode == "Side by side":
        a, b = st.columns(2)
        with a:
            render(systems["full"].answer(question), "Hybrid RAG (full)")
        with b:
            render(systems["naive"].answer(question), "Naive baseline")
    else:
        key = "full" if mode.startswith("Hybrid") else "naive"
        render(systems[key].answer(question), mode)
