import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from src.dense_retriever import DenseRetriever
    from src.metadata_builder import MetadataBuilder
    from src.schema_loader import SchemaLoader
    DENSE_AVAILABLE = True
except ImportError:
    DENSE_AVAILABLE = False


def test_semantic_paraphrase_retrieves_orders_table():
    if not DENSE_AVAILABLE:
        print("SKIP: sentence-transformers not installed in this environment")
        return
    schema = SchemaLoader().load()
    metadata = MetadataBuilder(schema).build_all()
    dense = DenseRetriever(metadata)

    # "bought"/"ordered" should surface tbl_ord_hdr even without the literal
    # word "purchase" appearing, unlike a pure lexical match.
    top_names = {name for name, _ in dense.rank("Which items did the customer order?")[:3]}
    assert "tbl_ord_hdr" in top_names

    top_names = {name for name, _ in dense.rank("customer feedback on a product")[:3]}
    assert "review" in top_names


if __name__ == "__main__":
    test_semantic_paraphrase_retrieves_orders_table()
    print("done")
