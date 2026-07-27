"""Hybrid retrieval via Reciprocal Rank Fusion (RRF).

Combines the BM25 (lexical) and Dense (semantic) rankings into a single
fused ranking. RRF works purely off rank position rather than raw scores,
which sidesteps the fact that BM25 and cosine-similarity scores live on
completely different scales and can't be averaged directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

if TYPE_CHECKING:
    # Only needed for type hints -- imported lazily so this module still
    # loads in environments where rank-bm25 / sentence-transformers (and
    # therefore bm25_retriever.py / dense_retriever.py) aren't installed.
    # HybridRetriever itself only relies on duck-typed .rank(query) objects.
    from .bm25_retriever import BM25Retriever
    from .dense_retriever import DenseRetriever

DEFAULT_RRF_K = 60


class HybridRetriever:
    """Fuses BM25 and Dense rankings for the same table metadata via RRF.

    RRF score for a table = sum over each ranker of 1 / (k + rank), where
    rank is the table's 1-indexed position in that ranker's output. Tables
    that rank highly in *either* ranker (and especially in both) surface to
    the top, without needing the two rankers' raw scores to be comparable.
    """

    def __init__(
        self,
        bm25: "BM25Retriever",
        dense: "DenseRetriever",
        k: int = DEFAULT_RRF_K,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.k = k

    def rank(self, query: str) -> List[Tuple[str, float]]:
        """Return (table_name, rrf_score) pairs sorted by descending score."""
        bm25_ranked = self.bm25.rank(query)
        dense_ranked = self.dense.rank(query)

        fused_scores: Dict[str, float] = {}
        for ranked in (bm25_ranked, dense_ranked):
            for position, (name, _score) in enumerate(ranked, start=1):
                fused_scores[name] = fused_scores.get(name, 0.0) + 1.0 / (self.k + position)

        return sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)
