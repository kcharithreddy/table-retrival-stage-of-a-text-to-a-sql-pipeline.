"""Lexical (BM25) retrieval over table metadata."""

from __future__ import annotations

from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

from .metadata_builder import TableMetadata
from .text_utils import tokenize

__all__ = ["BM25Retriever", "tokenize"]


class BM25Retriever:
    """Ranks tables against a query using BM25 lexical matching."""

    def __init__(self, table_metadata: Dict[str, TableMetadata]) -> None:
        self.table_names = list(table_metadata.keys())
        corpus = [tokenize(table_metadata[name].text) for name in self.table_names]
        self._bm25 = BM25Okapi(corpus)

    def rank(self, query: str) -> List[Tuple[str, float]]:
        """Return (table_name, score) pairs sorted by descending BM25 score."""
        query_tokens = tokenize(query)
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(zip(self.table_names, scores), key=lambda pair: pair[1], reverse=True)
        return ranked
