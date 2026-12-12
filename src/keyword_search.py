"""BM25 keyword search (independent of embeddings)."""
from __future__ import annotations

import math
import re

from rank_bm25 import BM25Okapi

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it me my of on or "
    "per the to was what when which who will with you your".split())

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def normalise(word: str) -> str:
    """Very light plural handling: fees -> fee, policies -> policy."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    text = text.lower().replace(",", "")  # 5,000 -> 5000
    return [normalise(w) for w in TOKEN_PATTERN.findall(text) if w not in STOPWORDS]


class _BM25(BM25Okapi):
    """BM25Okapi with an IDF that stays positive on very small collections."""

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


class KeywordIndex:
    def __init__(self, texts: list[str] | None = None):
        self.tokens = [tokenize(t) for t in (texts or [])]
        self.bm25 = _BM25(self.tokens) if any(self.tokens) else None

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return (position, BM25 score) for chunks sharing at least one term."""
        terms = tokenize(query)
        if self.bm25 is None or not terms or top_k <= 0:
            return []
        scores = self.bm25.get_scores(terms)
        wanted = set(terms)
        matches = [(i, float(scores[i])) for i, doc in enumerate(self.tokens)
                   if wanted.intersection(doc)]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return matches[:top_k]
