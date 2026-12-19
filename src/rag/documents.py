"""Core document and chunk data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A loaded document with its raw content and metadata."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A piece of a document produced by a chunker."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
