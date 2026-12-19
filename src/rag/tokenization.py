"""Simple, dependency-free text tokenization."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase ``text`` and split it into alphanumeric tokens."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())
