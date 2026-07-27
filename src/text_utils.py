"""Shared text-normalization helpers with no third-party dependencies.

Kept separate from bm25_retriever.py so tokenization can be unit-tested
even in environments where rank-bm25 isn't installed yet.
"""

from __future__ import annotations

import re
from typing import List

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase, split on underscores/non-alphanumerics, extract word tokens.

    "refund_status" -> ["refund", "status"]
    """
    normalized = text.lower().replace("_", " ")
    return _TOKEN_RE.findall(normalized)
