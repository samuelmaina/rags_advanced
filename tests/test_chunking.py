"""Tests for document chunking."""

from rag.chunking import chunk_document, chunk_text
from rag.documents import Chunk, Document


def test_chunk_text_empty_returns_empty() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_chunk_text_shorter_than_size_returns_single() -> None:
    text = "hello world"
    assert chunk_text(text, chunk_size=100, chunk_overlap=10) == [text]


def test_chunk_text_splits_with_overlap() -> None:
    text = "a" * 100
    chunks = chunk_text(text, chunk_size=40, chunk_overlap=10)
    assert len(chunks) == 3
    # adjacent chunks share `overlap` characters
    assert chunks[0][-10:] == chunks[1][:10]
    assert chunks[1][-10:] == chunks[2][:10]


def test_chunk_text_invalid_args_raise() -> None:
    import pytest

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, chunk_overlap=-1)


def test_chunk_text_prefers_sentence_boundary() -> None:
    text = "First sentence here. Second sentence here. " + ("x" * 60)
    chunks = chunk_text(text, chunk_size=45, chunk_overlap=5)
    # first chunk should end at a sentence boundary, not mid-word
    assert chunks[0].endswith(".")
    assert all(c.strip() == c for c in chunks)
    assert all(c for c in chunks)


def test_chunk_text_skips_empty_chunks() -> None:
    text = "para one.\n\n\n\npara two."
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=5)
    assert all(c.strip() for c in chunks)
    assert len(chunks) >= 1


def test_chunk_text_merges_tiny_trailing_chunk() -> None:
    text = "a" * 41
    chunks = chunk_text(text, chunk_size=40, chunk_overlap=10, min_chunk_size=20)
    # trailing 1-char-ish remainder merged into previous chunk
    assert len(chunks) == 1
    assert len(chunks[0]) == 41


def test_chunk_document_preserves_metadata() -> None:
    doc = Document(content="x" * 100, metadata={"source": "a.md", "title": "A"})
    chunks = chunk_document(doc, chunk_size=40, chunk_overlap=10)
    assert len(chunks) == 3
    for i, c in enumerate(chunks):
        assert isinstance(c, Chunk)
        assert c.metadata["source"] == "a.md"
        assert c.metadata["title"] == "A"
        assert c.metadata["chunk_index"] == i
        assert c.metadata["total_chunks"] == 3


def test_chunk_document_empty_content() -> None:
    doc = Document(content="", metadata={"source": "empty.txt"})
    assert chunk_document(doc) == []
