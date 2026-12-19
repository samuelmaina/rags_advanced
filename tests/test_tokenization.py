"""Tests for text tokenization."""

from rag.tokenization import tokenize


def test_tokenize_lowercases_and_splits() -> None:
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_tokenize_handles_punctuation_and_whitespace() -> None:
    assert tokenize("a-b c\td\ne") == ["a", "b", "c", "d", "e"]


def test_tokenize_empty_returns_empty() -> None:
    assert tokenize("") == []
    assert tokenize("   ") == []
