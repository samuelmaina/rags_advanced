"""Lexical search from scratch: TF-IDF and BM25."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from .tokenization import tokenize


def _to_text(item: Any) -> str:
    if hasattr(item, "text"):
        return str(item.text)
    if hasattr(item, "content"):
        return str(item.content)
    return str(item)


class _LexicalIndex:
    """Shared bookkeeping for term frequencies and document frequencies."""

    def __init__(self, documents: list[Any]) -> None:
        self.documents = [_to_text(d) for d in documents]
        self.tokenized = [tokenize(d) for d in self.documents]
        self.num_docs = len(self.documents)
        self.doc_freqs: dict[str, int] = defaultdict(int)
        self.term_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        for tokens in self.tokenized:
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            for term in tf:
                self.doc_freqs[term] += 1
        self.avg_doc_len = (
            sum(self.doc_lengths) / self.num_docs if self.num_docs else 0.0
        )

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if self.num_docs == 0 or df == 0:
            return 0.0
        return math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)


class BM25(_LexicalIndex):
    def __init__(
        self,
        documents: list[Any],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        super().__init__(documents)
        self.k1 = k1
        self.b = b

    def score(self, query: str, index: int) -> float:
        if index >= self.num_docs or self.num_docs == 0:
            return 0.0
        tokens = tokenize(query)
        dl = self.doc_lengths[index]
        denom_norm = self.k1 * (1 - self.b + self.b * dl / (self.avg_doc_len or 1))
        tf = self.term_freqs[index]
        total = 0.0
        for term in tokens:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self.idf(term)
            total += idf * (f * (self.k1 + 1)) / (f + denom_norm)
        return total

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if self.num_docs == 0:
            return []
        scored = [(i, self.score(query, i)) for i in range(self.num_docs)]
        scored.sort(key=lambda x: x[1], reverse=True)
        if top_k is not None and top_k >= 0:
            scored = scored[:top_k]
        return scored


class TFIDF(_LexicalIndex):
    def score(self, query: str, index: int) -> float:
        if index >= self.num_docs or self.num_docs == 0:
            return 0.0
        tokens = tokenize(query)
        tf = self.term_freqs[index]
        total = 0.0
        for term in tokens:
            f = tf.get(term, 0)
            if f == 0:
                continue
            # sublinear tf
            tf_weight = 1 + math.log(f)
            total += tf_weight * self.idf(term)
        return total

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if self.num_docs == 0:
            return []
        scored = [(i, self.score(query, i)) for i in range(self.num_docs)]
        scored.sort(key=lambda x: x[1], reverse=True)
        if top_k is not None and top_k >= 0:
            scored = scored[:top_k]
        return scored
