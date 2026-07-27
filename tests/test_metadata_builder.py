import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metadata_builder import MetadataBuilder
from src.schema_loader import SchemaLoader


def test_metadata_built_for_every_table():
    schema = SchemaLoader().load()
    metadata = MetadataBuilder(schema).build_all()
    assert set(metadata.keys()) == set(schema["tables"].keys())


def test_metadata_is_not_just_the_table_name():
    schema = SchemaLoader().load()
    metadata = MetadataBuilder(schema).build_all()
    for name, meta in metadata.items():
        assert len(meta.text) > len(name) + 20
        assert "Columns:" in meta.text


def test_metadata_includes_relationships_when_present():
    schema = SchemaLoader().load()
    metadata = MetadataBuilder(schema).build_all()
    assert "references tbl_ord_hdr.ord_id" in metadata["tbl_ord_item"].text
    assert "references product.product_id" in metadata["tbl_ord_item"].text
