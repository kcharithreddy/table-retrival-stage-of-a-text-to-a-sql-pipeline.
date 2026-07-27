import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.text_utils import tokenize

try:
    from src.bm25_retriever import BM25Retriever
    from src.metadata_builder import MetadataBuilder
    from src.schema_loader import SchemaLoader
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False


def test_tokenizer_splits_underscored_columns():
    assert tokenize("refund_status") == ["refund", "status"]
    assert tokenize("Ship_Addr_ID") == ["ship", "addr", "id"]


def test_obvious_lexical_queries():
    if not BM25_AVAILABLE:
        print("SKIP: rank-bm25 not installed in this environment")
        return
    schema = SchemaLoader().load()
    metadata = MetadataBuilder(schema).build_all()
    bm25 = BM25Retriever(metadata)

    top = bm25.rank("Show refund amount and refund status")[0][0]
    assert top == "rfnd_log"

    top_pairs = bm25.rank("Show inventory available in each warehouse")[:2]
    top_names = {name for name, _ in top_pairs}
    assert top_names == {"inv_stock", "warehouse"}


if __name__ == "__main__":
    test_tokenizer_splits_underscored_columns()
    test_obvious_lexical_queries()
    print("done")
