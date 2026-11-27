from pathlib import Path

import pytest

from legalrag import build_system, load_corpus
from legalrag.chunking import make_chunks
from legalrag.corpus import parse_document
from legalrag.evaluate import context_precision, evaluate, load_questions
from legalrag.generate import LLMGenerator, Context, sentence_support
from legalrag.index import rrf
from legalrag.rewrite import QueryPlanner

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(ROOT / "data/demo_corpus")


@pytest.fixture(scope="module")
def cache():
    return {}


# ------------------------------------------------------------------ parsing
def test_corpus_parses_all_documents(corpus):
    assert set(corpus.docs) == {"ADP-2024", "ISP-2024", "SCA-CIR-2024-031", "SCA-CIR-2024-087"}
    p = corpus.get("ADP-2024 §9.2")
    assert "72 hours" in p.text and p.title == "Notification to the Board"


def test_gazette_statute_layout_is_parsed():
    txt = ("@doc_id: DPDP-2023\n@title: DPDP Act 2023\n\n"
           "3. Application of Act.–– Subject to the provisions of this Act, it shall—\n"
           "(a) apply to the processing of digital personal data within India;\n"
           "4. Grounds for processing personal data.–– (1) A person may process personal data.\n")
    info, provs = parse_document(txt, "x")
    assert [p.number for p in provs] == ["3", "4"]
    assert provs[0].title == "Application of Act" and "(a) apply" in provs[0].text


def test_heading_only_provisions_are_dropped():
    _, provs = parse_document("Section 1 Chapter heading\nSection 1.1 Real\nBody text here.\n", "d")
    assert [p.number for p in provs] == ["1.1"]


# ----------------------------------------------------------------- chunking
def test_chunk_strategies(corpus):
    fixed, sent, parent = (make_chunks(corpus, s) for s in ("fixed", "sentence", "parent"))
    assert all(c.parent_uid in corpus._by_uid for c in fixed + sent)
    assert all(c.text.startswith(corpus.get(c.parent_uid).doc_title) for c in sent)  # header prefix
    assert max(len(c.text) for c in fixed) <= 400


# --------------------------------------------------------------- fusion/metrics
def test_rrf_rewards_agreement_and_respects_weights():
    fused = dict(rrf([["a", "b", "c"], ["c", "b", "d"]]))
    assert fused["b"] > fused["a"] and fused["c"] > fused["d"]
    top = rrf([["a", "b"], ["b", "a"]], weights=[1, 3])[0][0]
    assert top == "b"


def test_context_precision():
    assert context_precision(["x", "g1", "y", "g2"], {"g1", "g2"}) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert context_precision(["x", "y"], {"g"}) == 0.0


# ------------------------------------------------------------------ planner
def test_planner_resolves_identifiers_and_documents(corpus):
    pl = QueryPlanner(corpus.alias_map())
    plan = pl.plan("What does sec 9(2) of the Data Protection Policy say?")
    assert [(r.number, r.doc_id) for r in plan.refs] == [("9.2", "ADP-2024")]
    plan = pl.plan("Para 3.2 of SCA/CIR/2024/087")
    assert [(r.number, r.doc_id) for r in plan.refs] == [("3.2", "SCA-CIR-2024-087")]
    assert pl.plan("What does clause 9.2 say?").refs[0].doc_id is None


def test_planner_decomposes_but_never_into_contentless_fragments(corpus):
    pl = QueryPlanner(corpus.alias_map())
    assert len(pl.plan("What are the MFA requirements and how often are access rights reviewed?").subqueries) == 2
    assert len(pl.plan("Who needs to be told about a data breach and how fast?").subqueries) == 1


def test_planner_expands_synonyms(corpus):
    sub = QueryPlanner(corpus.alias_map()).plan("Can we advertise to kids?").subqueries[0]
    assert "child" in sub.expanded


# ----------------------------------------------------------- end-to-end
def test_exact_reference_returns_exactly_that_provision(corpus, cache):
    a = build_system(corpus, "full", cache).answer("What does Section 9.2 of the Data Protection Policy say?")
    assert not a.abstained and a.cited_uids == ["ADP-2024 §9.2"] and "72 hours" in a.text


def test_ambiguous_reference_shows_all_matches_and_warns(corpus, cache):
    a = build_system(corpus, "full", cache).answer("What does clause 9.2 say?")
    assert {"ADP-2024 §9.2", "SCA-CIR-2024-031 §9.2"} <= set(a.cited_uids)
    assert any("more than one document" in n for n in a.notes)


def test_nonexistent_provision_abstains(corpus, cache):
    a = build_system(corpus, "full", cache).answer("What does Section 99.9 of the Data Protection Policy say?")
    assert a.abstained and not a.citations


@pytest.mark.parametrize("q", ["What is the maternity leave policy at Acme?",
                               "What does the HIPAA privacy rule require for medical records?",
                               "How is the CEO's annual bonus determined?"])
def test_out_of_scope_questions_abstain(corpus, cache, q):
    a = build_system(corpus, "full", cache).answer(q)
    assert a.abstained and not a.citations


def test_vague_question_asks_for_clarification(corpus, cache):
    a = build_system(corpus, "full", cache).answer("What is the rule?")
    assert a.abstained and "vague" in a.reason


def test_compound_question_cites_both_parts(corpus, cache):
    a = build_system(corpus, "full", cache).answer("What are the MFA requirements and how often are access rights reviewed?")
    assert {"ISP-2024 §2.3", "ISP-2024 §2.2"} <= set(a.cited_uids)


def test_every_cited_sentence_comes_from_its_cited_provision(corpus, cache):
    qs = load_questions(ROOT / "data/eval/questions.json")
    sysm = build_system(corpus, "full", cache)
    for q in qs:
        a = sysm.answer(q["q"])
        for c in a.citations:
            p = corpus.get(c.uid)
            assert sentence_support(c.sentence, f"{p.title}. {p.text}") >= 0.95, (q["q"], c)


def test_naive_baseline_never_abstains(corpus, cache):
    assert not build_system(corpus, "naive", cache).answer("What is the maternity leave policy at Acme?").abstained


# ---------------------------------------------------------- LLM verification
def _ctx():
    return [Context("ADP-2024 §9.2", "ADP-2024 Section 9.2", "Notification to the Board",
                    "A detailed report shall be submitted within 72 hours of becoming aware of the breach.", 0)]


def test_llm_generator_drops_uncited_fabricated_and_unsupported_sentences():
    out = ("A detailed report must be submitted within 72 hours of becoming aware of the breach. [ADP-2024 Section 9.2] "
           "Fines of up to 500 crore apply to every breach. [ADP-2024 Section 9.2] "
           "Staff must also tell the press immediately. "
           "The report goes to a made-up authority. [FAKE-1 Section 1.1]")
    res = LLMGenerator(lambda p: out).generate("breach deadline?", _ctx())
    assert [c.sentence[:20] for c in res.citations] == ["A detailed report mu"]
    assert res.unsupported and "3" in res.unsupported[0]


def test_llm_generator_not_found_abstains():
    assert LLMGenerator(lambda p: "NOT_FOUND").generate("q", _ctx()).abstained


# -------------------------------------------------------- regression guards
def test_blind_test_set_regression(corpus, cache):
    qs = load_questions(ROOT / "data/eval/test_questions.json")
    _, agg, _ = evaluate(build_system(corpus, "full", cache), qs)
    _, base, _ = evaluate(build_system(corpus, "naive", cache), qs)
    assert agg["recall"] >= 0.95
    assert agg["citation_precision"] >= base["citation_precision"] + 0.4
    assert agg["unsupported_answer_rate"] <= base["unsupported_answer_rate"] - 0.3
    assert agg["oos_abstain"] >= 0.8 and agg["false_refusal"] <= 0.2


def test_pdf_ingestion_with_sidecar_metadata(tmp_path):
    reportlab = pytest.importorskip("reportlab")
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    lines = ["THE EXAMPLE DATA ACT, 2023", "3. Application of Act.-- Subject to this Act, it shall apply to digital data.",
             "(a) within the territory of India;", "4. Grounds for processing.-- (1) A person may process data only for a lawful purpose.",
             "(2) The consent shall be free and specific."]
    c = canvas.Canvas(str(tmp_path / "act.pdf"), pagesize=A4)
    y = 800
    for ln in lines:
        c.drawString(40, y, ln); y -= 18
    c.save()
    (tmp_path / "act.pdf.meta").write_text("@doc_id: EX-ACT-2023\n@title: Example Data Act 2023\n@aliases: example act\n")
    corpus = load_corpus(tmp_path)
    assert list(corpus.docs) == ["EX-ACT-2023"]
    assert [p.number for p in corpus.provisions] == ["3", "4"]
    assert "lawful purpose" in corpus.get("EX-ACT-2023 §4").text


# ---------------------------------------------------------------- real corpus (DPDP / CSCRF / Cloud Framework)
REAL = Path(__file__).resolve().parents[1] / "data" / "corpus"


def _real():
    from legalrag import PRESETS, build_system, load_corpus
    return build_system(load_corpus(REAL), PRESETS["full"], {})


def test_real_subclause_reference():
    r = _real().answer("What does section 8(6) of the DPDP Act say?")
    assert not r.abstained and "intimation of such breach" in " ".join(c.sentence for c in r.citations)


def test_real_cscrf_code_reference():
    r = _real().answer("Explain RS.CO.S2")
    assert any(c.uid.endswith("RS.CO.S2") for c in r.citations)


def test_real_schedule_penalty():
    r = _real().answer("What is the maximum penalty for failing to take reasonable security safeguards?")
    assert any("Schedule item 1" in c.uid for c in r.citations)


def test_real_abstains_on_unseen_regime():
    s = _real()
    assert s.answer("What is the GDPR fine for a data breach?").abstained
    assert s.answer("What is the maternity leave policy for employees?").abstained


def test_real_abstains_on_random_general_questions():
    s = _real()
    for q in ["Capital of france", "who won the world cup", "tell me a joke", "what is python"]:
        assert s.answer(q).abstained, q
