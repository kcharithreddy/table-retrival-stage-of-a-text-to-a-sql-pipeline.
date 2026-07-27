"""Local dense (embedding-based) retrieval over table metadata.

Uses a local sentence-transformers model so no hosted/cloud LLM API is
required. Embeddings are computed once for all table metadata and cached
in memory; query embeddings are computed per-call and compared with the
dot product (valid as cosine similarity because embeddings are normalized).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from .metadata_builder import TableMetadata

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class DenseRetriever:
    """Ranks tables against a query using local sentence-embedding similarity."""

    def __init__(
        self,
        table_metadata: Dict[str, TableMetadata],
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.table_names = list(table_metadata.keys())
        self.model = SentenceTransformer(model_name)

        corpus_texts = [table_metadata[name].text for name in self.table_names]
        # normalize_embeddings=True lets us use a plain dot product as
        # cosine similarity instead of dividing by vector norms each time.
        self._table_embeddings = self.model.encode(
            corpus_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def rank(self, query: str) -> List[Tuple[str, float]]:
        """Return (table_name, cosine_similarity) pairs sorted descending."""
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        scores = self._table_embeddings @ query_embedding
        ranked = sorted(
            zip(self.table_names, scores.tolist()),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked
