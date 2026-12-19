"""Document ingestion helpers for local files."""

from __future__ import annotations

from pathlib import Path

from .documents import Document


def load_text(path: str | Path) -> Document:
    """Load a plain-text file into a ``Document``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    content = p.read_text(encoding="utf-8")
    return Document(content=content, metadata={"source": str(p), "type": "text"})


def load_markdown(path: str | Path) -> Document:
    """Load a Markdown file, extracting a title from the first H1 if present."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    content = p.read_text(encoding="utf-8")
    title: str | None = None
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            break
    return Document(
        content=content,
        metadata={"source": str(p), "type": "markdown", "title": title},
    )
