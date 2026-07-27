import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hybrid_retriever import HybridRetriever

try:
    from src.bm25_retriever import BM25Retriever
    from src.dense_retriever import DenseRetriever
    from src.metadata_builder import MetadataBuilder
    from src.schema_loader import SchemaLoader
    RETRIEVERS_AVAILABLE = True
except ImportError:
    RETRIEVERS_AVAILABLE = False


class _FakeRanker:
    """Minimal stand-in for BM25Retriever/DenseRetriever's .rank() interface."""

    def __init__(self, ranking):
        self._ranking = ranking

    def rank(self, query):
        return self._ranking


def test_rrf_rewards_agreement_between_rankers():
    # "orders" ranks #1 in both lists, so it should win the fused ranking
    # even though "reviews" is #1 by raw BM25 score alone would not apply
    # here (raw scores aren't used at all -- only rank position).
    bm25 = _FakeRanker([("orders", 9.0), ("reviews", 1.0), ("returns", 0.5)])
    dense = _FakeRanker([("orders", 0.8), ("returns", 0.75), ("products", 0.2), ("reviews", 0.1)])

    hybrid = HybridRetriever(bm25, dense, k=60)
    ranked = hybrid.rank("irrelevant, rank() is stubbed")

    assert ranked[0][0] == "orders"
    names_in_order = [name for name, _ in ranked]
    assert names_in_order == ["orders", "returns", "reviews", "products"]


def test_rrf_score_formula():
    # rank 1 and rank 1 -> 1/(60+1) + 1/(60+1)
    bm25 = _FakeRanker([("a", 5.0), ("b", 4.0)])
    dense = _FakeRanker([("a", 0.9), ("b", 0.8)])

    hybrid = HybridRetriever(bm25, dense, k=60)
    ranked = dict(hybrid.rank("query"))

    assert abs(ranked["a"] - (2 / 61)) < 1e-9
    assert abs(ranked["b"] - (2 / 62)) < 1e-9


def test_hybrid_end_to_end_with_real_retrievers():
    if not RETRIEVERS_AVAILABLE:
        print("SKIP: rank-bm25/sentence-transformers not installed in this environment")
        return
    schema = SchemaLoader().load()
    metadata = MetadataBuilder(schema).build_all()
    bm25 = BM25Retriever(metadata)
    dense = DenseRetriever(metadata)
    hybrid = HybridRetriever(bm25, dense)

    top_names = {name for name, _ in hybrid.rank("Show refund amount and refund status")[:2]}
    assert "rfnd_log" in top_names


if __name__ == "__main__":
    test_rrf_rewards_agreement_between_rankers()
    test_rrf_score_formula()
    test_hybrid_end_to_end_with_real_retrievers()
    print("done")
