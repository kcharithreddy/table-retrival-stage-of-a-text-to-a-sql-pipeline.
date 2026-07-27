"""Development CLI for Tabel.

Current stage: BM25 vs. Dense vs. Hybrid (RRF) retrieval comparison (see
AGENTS.md section 29). Schema-graph reasoning and adaptive cutoff are not
wired in yet -- this CLI is for comparing the rankers side by side.
"""

from __future__ import annotations

from src.bm25_retriever import BM25Retriever
from src.dense_retriever import DenseRetriever
from src.hybrid_retriever import HybridRetriever
from src.metadata_builder import MetadataBuilder
from src.schema_loader import SchemaLoader

BASELINE_QUERIES = [
    "Show all product reviews and ratings",
    "Show refund amount and refund status",
    "Show inventory available in each warehouse",
    "Find customers who purchased products but never submitted a review.",
]

TOP_N = 5


def print_ranking(label: str, ranked: list[tuple[str, float]], top_n: int = TOP_N) -> None:
    print(f"{label}:")
    for i, (name, score) in enumerate(ranked[:top_n], start=1):
        print(f"  {i}. {name:<22} {score:.4f}")


def compare(query: str, bm25: BM25Retriever, dense: DenseRetriever, hybrid: HybridRetriever) -> None:
    print("=" * 70)
    print(f"Query: {query}")
    print("-" * 70)
    print_ranking("BM25", bm25.rank(query))
    print()
    print_ranking("Dense", dense.rank(query))
    print()
    print_ranking("Hybrid (RRF)", hybrid.rank(query))
    print()


def main() -> None:
    schema = SchemaLoader().load()
    table_metadata = MetadataBuilder(schema).build_all()

    bm25 = BM25Retriever(table_metadata)
    dense = DenseRetriever(table_metadata)
    hybrid = HybridRetriever(bm25, dense)

    for query in BASELINE_QUERIES:
        compare(query, bm25, dense, hybrid)

    print("Enter a custom question (blank to quit):")
    while True:
        query = input("Question: ").strip()
        if not query:
            break
        compare(query, bm25, dense, hybrid)


if __name__ == "__main__":
    main()
