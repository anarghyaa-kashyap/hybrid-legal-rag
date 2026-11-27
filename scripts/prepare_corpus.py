"""Convert the official PDFs into clean, human-reviewable annotated text files (data/corpus/).

    python scripts/prepare_corpus.py --dpdp DPDP.pdf --cscrf CSCRF.pdf --cloud CLOUD.pdf

Scope decisions (so nothing is indexed by accident):
  DPDP Act 2023      all 44 sections + the 7 penalty rows of the Schedule
  SEBI CSCRF 2024    circular body (numbered paragraphs) + Part I: Objectives, Standards and Box Items.
                     NOT indexed: Part II guideline tables, Part III report formats, Part IV annexures.
  SEBI Cloud 2023    circular body + Principles 1-9. NOT indexed: definitions, appendices.
The SEBI PDFs are bilingual (Hindi/English columns); Hindi lines are dropped by script ratio.
Review the generated files before trusting any evaluation numbers: PDF extraction is imperfect.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
Line = tuple[int, str]  # (1-based page, text)

DPDP_TITLES = [
    "Short title and commencement", "Definitions", "Application of Act", "Grounds for processing personal data",
    "Notice", "Consent", "Certain legitimate uses", "General obligations of Data Fiduciary",
    "Processing of personal data of children", "Additional obligations of Significant Data Fiduciary",
    "Right to access information about personal data", "Right to correction and erasure of personal data",
    "Right of grievance redressal", "Right to nominate", "Duties of Data Principal",
    "Processing of personal data outside India", "Exemptions", "Establishment of Board",
    "Composition and qualifications for appointment of Chairperson and Members",
    "Salary, allowances payable to and term of office",
    "Disqualifications for appointment and continuation as Chairperson and Members of Board",
    "Resignation by Members and filling of vacancy", "Proceedings of Board", "Officers and employees of Board",
    "Members and officers to be public servants", "Powers of Chairperson", "Powers and functions of Board",
    "Procedure to be followed by Board", "Appeal to Appellate Tribunal",
    "Orders passed by Appellate Tribunal to be executable as decree", "Alternate dispute resolution",
    "Voluntary undertaking", "Penalties",
    "Crediting sums realised by way of penalties to Consolidated Fund of India",
    "Protection of action taken in good faith", "Power to call for information",
    "Power of Central Government to issue directions", "Consistency with other laws", "Bar of jurisdiction",
    "Power to make rules", "Laying of rules and certain notifications", "Power to amend Schedule",
    "Power to remove difficulties", "Amendments to certain Acts",
]


# ----------------------------------------------------------------------------- helpers
def read_pages(pdf: str) -> list[list[str]]:
    return [(p.extract_text() or "").splitlines() for p in PdfReader(pdf).pages]


def deva_ratio(line: str) -> float:
    chars = [c for c in line if not c.isspace()]
    return sum("ऀ" <= c <= "ॿ" for c in chars) / max(1, len(chars))


def english_lines(pages: list[list[str]], first: int, last: int) -> list[Line]:
    out: list[Line] = []
    for pno in range(first, last + 1):
        for l in pages[pno - 1]:
            l = l.strip()
            if l and deva_ratio(l) < 0.15 and not re.fullmatch(r"\d{1,3}", l):
                out.append((pno, l))
    return out


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def short_title(first_line: str, default: str, limit: int = 60) -> str:
    head = re.sub(r"^\w{1,4}\.\s+", "", first_line)
    m = re.match(r"(.{3,%d}?)(?::| [–-] )" % limit, head)
    if m:
        return clean(m.group(1))
    return default


def sequential(lines: list[Line], start: int = 1, stop=None) -> list[dict]:
    """Split lines into numbered paragraphs 'N. text' where N must be the next expected number."""
    out, expected = [], start
    for pno, l in lines:
        if stop and stop(l):
            break
        m = re.match(r"^(\d{1,2})\.\s+(?=\S)", l)
        if m and int(m.group(1)) == expected:
            out.append({"n": expected, "page": pno, "lines": [l[m.end():]]})
            expected += 1
        elif out:
            out[-1]["lines"].append(l)
    return out


def header(doc_id: str, title: str, typ: str, aliases: list[str], label: str) -> str:
    return (f"@doc_id: {doc_id}\n@title: {title}\n@type: {typ}\n@aliases: {'; '.join(aliases)}\n@label: {label}\n\n")


def prov(label: str, number: str, title: str, page: int, body: str) -> str:
    return f"{label} {number} {title} @p{page}\n{clean(body)}\n\n"


# ----------------------------------------------------------------------------- DPDP
def build_dpdp(pdf: str) -> tuple[str, dict]:
    pages = read_pages(pdf)
    raw: list[Line] = [(i, l.rstrip()) for i, ls in enumerate(pages, 1) for l in ls]
    start = next(i for i, (_, l) in enumerate(raw) if l.strip() == "CHAPTER I")
    raw = raw[start:]
    sched_at = next(i for i, (_, l) in enumerate(raw) if l.startswith("Breach of provisions of"))
    main, sched = raw[:sched_at], raw[sched_at:]

    drop = [re.compile(p) for p in (r"^\d+\s+THE GAZETTE OF INDIA", r"^SEC\.\s*\d+\]", r"^\d+ of \d{4}\.$",
                                    r"^CHAPTER [IVX]+$")]
    cleaned: list[Line] = []
    skip_caps = False
    for pno, l in main:
        s = l.strip()
        if not s or any(d.match(s) for d in drop):
            skip_caps = bool(re.match(r"^CHAPTER [IVX]+$", s))
            continue
        if skip_caps:  # the all-caps chapter title line that follows "CHAPTER II"
            skip_caps = False
            if s.isupper():
                continue
        cleaned.append((pno, s))

    # page-1 Gazette banner (garbled Hindi font + registration lines) sits between section 1 and the Act's title block
    a = next((i for i, (_, l) in enumerate(cleaned) if l == "vlk/kkj.k"), None)
    b = next((i for i, (_, l) in enumerate(cleaned) if l.startswith("CG-DL-E-")), None)
    if a is not None and b is not None:
        del cleaned[a:b + 1]
    # marginal headings are printed as short wrapped lines away from their section: remove them globally
    removed = 0
    for title in DPDP_TITLES:
        target = norm(title)
        done = False
        for i in range(len(cleaned)):
            if done:
                break
            if len(cleaned[i][1]) > 45:
                continue
            for j in range(i + 1, min(i + 9, len(cleaned)) + 1):
                if len(cleaned[j - 1][1]) > 45:
                    break
                if norm(" ".join(x[1] for x in cleaned[i:j])) == target:
                    del cleaned[i:j]
                    removed += 1
                    done = True
                    break
    secs = sequential(cleaned, 1)
    out = header("DPDP-2023", "Digital Personal Data Protection Act, 2023", "statute",
                 ["dpdp act", "dpdp act 2023", "dpdp", "digital personal data protection act",
                  "digital personal data protection act 2023", "data protection act 2023"], "Section")
    for s in secs:
        out += prov("Section", str(s["n"]), DPDP_TITLES[s["n"] - 1] if s["n"] <= 44 else f"Section {s['n']}",
                    s["page"], " ".join(s["lines"]))

    # Schedule: columns are extracted one after another; re-pair breach rows with penalties by order
    texts = [l.strip() for _, l in sched]
    i_sl = next(i for i, t in enumerate(texts) if t.startswith("Sl. No."))
    breach_lines = [t for t in texts[1:i_sl] if t != "(2)"]
    i_pen = next(i for i, t in enumerate(texts) if t == "Penalty")
    i_end = next(i for i, t in enumerate(texts) if t.startswith("THE") and "SCHEDULE" in t)
    pen_lines = [t for t in texts[i_pen + 1:i_end] if t != "(3)"]
    breaches, cur = [], []
    for t in breach_lines:
        cur.append(t)
        if t.endswith("."):
            breaches.append(" ".join(cur)); cur = []
    pens, cur = [], []
    for t in pen_lines:
        if re.match(r"^(May extend|Up to)", t) and cur:
            pens.append(" ".join(cur)); cur = []
        cur.append(t)
    if cur:
        pens.append(" ".join(cur))
    assert len(breaches) == len(pens) == 7, (len(breaches), len(pens))
    for k, (b, p) in enumerate(zip(breaches, pens), 1):
        out += prov("Schedule item", str(k), "Penalty for breach (Schedule, section 33(1))", sched[0][0],
                    f"Breach of provisions of this Act or rules made thereunder: {b} Penalty: {p}")
    # diagnostics: leftover short lines that look like un-removed marginal headings
    leftovers = [l for _, l in cleaned if len(l) < 28 and not l.startswith("(") and not re.match(r"^[a-z]\)|^[ivx]+\.", l)]
    return out, {"sections": len(secs), "margin_titles_removed": removed, "short_leftover_lines": leftovers[:25]}


# ----------------------------------------------------------------------------- CSCRF
CSCRF_NOISE = re.compile(r"^(CSCRF|Page \d+ of 205|Version 1\.0|Figure \d+:.*)$")


def build_cscrf(pdf: str) -> tuple[str, dict]:
    pages = read_pages(pdf)
    out = header("SEBI-CSCRF-2024", "SEBI Cybersecurity and Cyber Resilience Framework (CSCRF) circular, 20 August 2024",
                 "regulatory_circular",
                 ["cscrf", "sebi cscrf", "cybersecurity and cyber resilience framework", "cyber resilience framework",
                  "sebi cybersecurity circular", "sebi/ho/itd-1/itd_csc_ext/p/cir/2024/113"], "Para")
    body = [(p, l) for p, l in english_lines(pages, 1, 10) if not CSCRF_NOISE.match(l)]
    paras = sequential(body, 1, stop=lambda l: l.lower().startswith("yours faithfully"))
    for p in paras:
        text = " ".join(p["lines"])
        out += prov("Para", str(p["n"]), short_title(text, f"Circular paragraph {p['n']}"), p["page"], text)

    lines = [(p, l) for p, l in english_lines(pages, 53, 78) if not CSCRF_NOISE.match(l)]
    code = title = mode = None
    cur: dict | None = None
    expected = 1
    items: list[dict] = []

    def flush():
        nonlocal cur
        if cur:
            items.append(cur)
        cur = None

    for pno, l in lines:
        if re.match(r"^\d+\.\s+Exemption Table", l):  # Table 25 (standards exempted for small REs) is not indexed
            flush()
            break
        h = re.match(r"^\d\.\d\.\s+([A-Z]{2}\.[A-Z]{2}):\s+(.+)$", l)
        if h:
            flush(); code, title, mode, expected = h.group(1), h.group(2).strip(), None, 1
            continue
        if re.match(r"^\d\.\s+Cyber Resilience Goal", l) or re.match(r"^(RESPOND|RECOVER|DETECT)$", l):
            flush(); mode = None
            continue
        if code and re.match(rf"^i\.\s+{re.escape(code)}:\s*Objective", l):
            flush(); mode = "objective"
            cur = {"label": "Objective", "number": f"{code}.O", "title": title, "page": pno, "lines": []}
            continue
        if code and re.match(rf"^ii\.\s+{re.escape(code)}:\s*Standard", l):
            flush(); mode, expected = "standard", 1
            continue
        b = re.match(r"^Box Item (\d+):\s*(.*)$", l)
        if b:
            flush(); mode = "box"
            cur = {"label": "Box Item", "number": b.group(1), "title": clean(b.group(2)) or f"Box Item {b.group(1)}",
                   "page": pno, "lines": []}
            continue
        if mode == "standard":
            m = re.match(r"^(\d{1,2})\.\s+(?=\S)", l)
            if m and int(m.group(1)) == expected:
                flush()
                cur = {"label": "Standard", "number": f"{code}.S{expected}", "title": title, "page": pno,
                       "lines": [l[m.end():]]}
                expected += 1
                continue
        if cur is not None:
            cur["lines"].append(l)
    flush()
    for it in items:
        if it["lines"]:
            out += prov(it["label"], it["number"], it["title"], it["page"], " ".join(it["lines"]))
    kinds = {k: sum(i["label"] == k for i in items) for k in ("Objective", "Standard", "Box Item")}
    return out, {"circular_paragraphs": len(paras), **kinds}


# ----------------------------------------------------------------------------- Cloud
ROMAN = r"(?:xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i)"


def build_cloud(pdf: str) -> tuple[str, dict]:
    pages = read_pages(pdf)
    out = header("SEBI-CLOUD-2023",
                 "SEBI Framework for Adoption of Cloud Services by SEBI Regulated Entities (circular, 6 March 2023)",
                 "regulatory_circular",
                 ["cloud framework", "sebi cloud framework", "cloud circular", "cloud services framework",
                  "framework for adoption of cloud services", "sebi/ho/itd/itd_vapt/p/cir/2023/033"], "Para")
    paras = sequential(english_lines(pages, 1, 8), 1, stop=lambda l: l.lower().startswith("yours faithfully"))
    for p in paras:
        text = " ".join(p["lines"])
        out += prov("Para", str(p["n"]), short_title(text, f"Circular paragraph {p['n']}"), p["page"], text)

    principle, ptitle, k = None, "", 0
    blocks: list[dict] = []
    for pno, l in english_lines(pages, 17, 51):
        m = re.match(r"^Principle (\d+):\s*(.*)$", l)
        if m:
            principle, ptitle, k = int(m.group(1)), clean(m.group(2)), 1
            blocks.append({"n": f"P{principle}.{k}", "title": ptitle, "page": pno, "lines": []})
            continue
        r = re.match(rf"^({ROMAN})\.\s+(?=\S)", l)
        if r and principle:
            k += 1
            rest = l[r.end():]
            t = short_title(rest, " ".join(rest.split()[:8]) + "…")
            blocks.append({"n": f"P{principle}.{k}", "title": t, "page": pno, "lines": [rest]})
            continue
        if blocks:
            blocks[-1]["lines"].append(l)
    for b in blocks:
        if b["lines"]:
            out += prov("Item", b["n"], b["title"], b["page"], " ".join(b["lines"]))
    return out, {"circular_paragraphs": len(paras), "principle_items": sum(bool(b["lines"]) for b in blocks)}


HEAD_RE = re.compile(r"^(Section|Para|Standard|Objective|Box Item|Item|Schedule item) ")


def repair_spacing(texts: list[str]) -> tuple[list[str], int]:
    """PDF justification splits words ("s hall", "implement ed"). Join two adjacent fragments only if the
    merged word occurs in the corpus and is MORE frequent than either fragment (so "in to" is left alone)."""
    core = lambda w: re.sub(r"^\W+|\W+$", "", w).lower()
    from collections import Counter
    freq: Counter = Counter()
    for t in texts:
        for line in t.splitlines():
            if not HEAD_RE.match(line):
                freq.update(c for c in map(core, line.split()) if c.isalpha())
    merges, out = 0, []
    for t in texts:
        lines = []
        for line in t.splitlines():
            if HEAD_RE.match(line) or not line.strip():
                lines.append(line)
                continue
            words, res, i = line.split(), [], 0
            while i < len(words):
                w = words[i]
                if i + 1 < len(words):
                    a, b = core(w), core(words[i + 1])
                    trailing_ok = w[-1].isalpha() and words[i + 1][0].isalpha()
                    if trailing_ok and a.isalpha() and b.isalpha():
                        m = a + b
                        if freq[m] >= 2 and freq[m] > max(freq[a], freq[b]):
                            res.append(w + words[i + 1]); i += 2; merges += 1
                            continue
                res.append(w); i += 1
            lines.append(" ".join(res))
        out.append("\n".join(lines) + "\n")
    return out, merges


def main():
    up = Path("/mnt/user-data/uploads")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpdp", default=str(up / "c8eb4d1d-pjackfruit.pdf"))
    ap.add_argument("--cscrf", default=str(up / "4a79ea5d-1724326790365.pdf"))
    ap.add_argument("--cloud", default=str(up / "3e3cf177-1678112480131.pdf"))
    ap.add_argument("--out", default=str(ROOT / "data/corpus"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.txt"):
        old.unlink()
    built = []
    for name, fn, pdf in (("10_dpdp_act_2023.txt", build_dpdp, a.dpdp), ("11_sebi_cscrf_2024.txt", build_cscrf, a.cscrf),
                          ("12_sebi_cloud_framework_2023.txt", build_cloud, a.cloud)):
        text, info = fn(pdf)
        built.append((name, text, info))
    fixed, merges = repair_spacing([t for _, t, _ in built])
    for (name, _, info), text in zip(built, fixed):
        (out / name).write_text(text, encoding="utf-8")
        print(name, len(text), "chars", {k: v for k, v in info.items() if k != "short_leftover_lines"})
    print("split-word repairs:", merges)


if __name__ == "__main__":
    main()
