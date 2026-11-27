"""Shared text analysis: tokenisation, stemming, sentence splitting."""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_stemmer = PorterStemmer()
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
# keep "no"/"not"-style negations out of the stop list: they change legal meaning
STOP = frozenset(ENGLISH_STOP_WORDS) - {"not", "no", "without", "nor"}
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(])")


@lru_cache(maxsize=50_000)
def stem(token: str) -> str:
    if any(ch.isdigit() for ch in token):
        return token
    return _stemmer.stem(token)


def analyze(text: str, keep_stop: bool = False) -> list[str]:
    """Lower-case, tokenise and stem. Identifier tokens such as '9.2' are kept whole."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if not keep_stop and tok in STOP:
            continue
        out.append(stem(tok))
    return out


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
