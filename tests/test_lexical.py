"""Tests for lexical search (TF-IDF and BM25)."""

from rag.lexical import BM25, TFIDF


CORPUS = [
    "the cat sat on the mat",
    "the dog played in the park",
    "cats and dogs are friends",
]


def test_bm25_ranks_relevant_doc_first() -> None:
    index = BM25(CORPUS)
    results = index.search("cat mat", top_k=3)
    assert results[0][0] == 0
    assert results[0][1] > 0


def test_bm25_top_k_limits_results() -> None:
    index = BM25(CORPUS)
    results = index.search("the", top_k=2)
    assert len(results) == 2


def test_bm25_no_match_returns_empty_or_zero() -> None:
    index = BM25(CORPUS)
    results = index.search("zzzzz", top_k=3)
    assert all(score == 0 for _, score in results) or results == []


def test_bm25_empty_corpus() -> None:
    index = BM25([])
    assert index.search("cat") == []


def test_tfidf_ranks_relevant_doc_first() -> None:
    index = TFIDF(CORPUS)
    results = index.search("cat mat", top_k=3)
    assert results[0][0] == 0
    assert results[0][1] > 0


def test_tfidf_sorted_descending() -> None:
    index = TFIDF(CORPUS)
    results = index.search("the", top_k=3)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)
