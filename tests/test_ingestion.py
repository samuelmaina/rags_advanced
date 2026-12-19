"""Tests for document ingestion."""

from pathlib import Path

from rag.documents import Document
from rag.ingestion import load_markdown, load_text


def test_load_text(tmp_path: Path) -> None:
    p = tmp_path / "note.txt"
    p.write_text("Hello world.\nSecond line.", encoding="utf-8")
    doc = load_text(p)
    assert isinstance(doc, Document)
    assert doc.content == "Hello world.\nSecond line."
    assert doc.metadata["source"] == str(p)
    assert doc.metadata["type"] == "text"


def test_load_markdown_extracts_title(tmp_path: Path) -> None:
    p = tmp_path / "guide.md"
    p.write_text("# My Guide\n\nBody text here.", encoding="utf-8")
    doc = load_markdown(p)
    assert doc.content == "# My Guide\n\nBody text here."
    assert doc.metadata["title"] == "My Guide"
    assert doc.metadata["type"] == "markdown"


def test_load_markdown_no_title(tmp_path: Path) -> None:
    p = tmp_path / "notitle.md"
    p.write_text("Just body, no heading.", encoding="utf-8")
    doc = load_markdown(p)
    assert doc.metadata["title"] is None
    assert doc.metadata["type"] == "markdown"


def test_load_text_missing_file_raises() -> None:
    import pytest

    with pytest.raises(FileNotFoundError):
        load_text("/no/such/file.txt")
