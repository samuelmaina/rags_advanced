"""Text and document chunking utilities.

Best practices applied here:
- validate all arguments up front
- skip blank/whitespace-only chunks
- prefer sentence/paragraph boundaries over mid-word splits
- use overlap to keep context across chunk boundaries
- merge a tiny trailing remainder into the previous chunk
- keep each chunk stripped and non-empty
"""

from __future__ import annotations

from .documents import Chunk, Document

_SENTENCE_SEPARATORS = (". ", "? ", "! ", "\n", "; ", ", ")


def _validate(chunk_size: int, chunk_overlap: int, min_chunk_size: int | None) -> None:
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValueError("chunk_overlap must be a non-negative integer")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if min_chunk_size is not None and (
        not isinstance(min_chunk_size, int) or min_chunk_size <= 0
    ):
        raise ValueError("min_chunk_size must be a positive integer when provided")


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    min_chunk_size: int | None = None,
) -> list[str]:
    """Split ``text`` into overlapping, boundary-aware chunks.

    Returns an empty list for blank input. Raises ``ValueError`` for invalid
    size/overlap arguments.
    """
    _validate(chunk_size, chunk_overlap, min_chunk_size)
    if min_chunk_size is None:
        min_chunk_size = max(1, chunk_size // 4)

    if not text or not text.strip():
        return []

    n = len(text)
    slices: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)

        # Prefer ending at a sentence/paragraph boundary inside the window.
        if end < n:
            window = text[start:end]
            best = -1
            for sep in _SENTENCE_SEPARATORS:
                idx = window.rfind(sep)
                if idx == -1:
                    continue
                candidate = idx + len(sep)
                if candidate >= chunk_size // 2 and candidate > best:
                    best = candidate
            if best != -1:
                end = start + best

        if end <= start:
            end = min(start + chunk_size, n)
            if end <= start:
                break

        slices.append((start, end))

        if end >= n:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    # Merge a tiny trailing remainder into the previous chunk.
    if len(slices) >= 2:
        last_start, last_end = slices[-1]
        if (last_end - last_start) < min_chunk_size:
            prev_start, _ = slices[-2]
            slices[-2] = (prev_start, last_end)
            slices.pop()

    chunks: list[str] = []
    for s, e in slices:
        piece = text[s:e].strip()
        if piece:
            chunks.append(piece)
    return chunks


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    min_chunk_size: int | None = None,
) -> list[Chunk]:
    """Chunk a document, copying its metadata onto every chunk."""
    pieces = chunk_text(
        document.content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
    )
    total = len(pieces)
    result: list[Chunk] = []
    for index, piece in enumerate(pieces):
        metadata = dict(document.metadata)
        metadata["chunk_index"] = index
        metadata["total_chunks"] = total
        result.append(Chunk(text=piece, metadata=metadata))
    return result
