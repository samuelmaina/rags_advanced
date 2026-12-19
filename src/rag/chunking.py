"""Text and document chunking utilities."""

from __future__ import annotations

from .documents import Chunk, Document


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Split ``text`` into overlapping fixed-size chunks.

    Returns an empty list for blank input. Raises ``ValueError`` for invalid
    size/overlap arguments.
    """
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValueError("chunk_overlap must be a non-negative integer")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if not text or not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - chunk_overlap
    return chunks


def chunk_document(
    document: Document, chunk_size: int = 500, chunk_overlap: int = 50
) -> list[Chunk]:
    """Chunk a document, copying its metadata onto every chunk."""
    pieces = chunk_text(document.content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    total = len(pieces)
    result: list[Chunk] = []
    for index, piece in enumerate(pieces):
        metadata = dict(document.metadata)
        metadata["chunk_index"] = index
        metadata["total_chunks"] = total
        result.append(Chunk(text=piece, metadata=metadata))
    return result
