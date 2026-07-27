import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schema_loader import SchemaLoader

EXPECTED_TABLES = {
    "customer", "cust_addr", "seller_mst", "category", "product", "inv_stock",
    "warehouse", "tbl_ord_hdr", "tbl_ord_item", "pay_trn", "ship_hdr",
    "return_req", "rfnd_log", "coupon", "review", "cart_item",
    "wishlist_item", "recently_viewed", "recommendation_log",
}


def test_all_tables_load():
    # Note: AGENTS.md prose says "18 tables" but the enumerated table list
    # in the same document actually contains 19 entries. We treat the
    # enumerated list as the source of truth (see README "Limitations").
    schema = SchemaLoader().load()
    assert set(schema["tables"].keys()) == EXPECTED_TABLES
    assert len(schema["tables"]) == len(EXPECTED_TABLES)


def test_foreign_keys_point_to_valid_tables():
    schema = SchemaLoader().load()
    tables = schema["tables"]
    for table_name, definition in tables.items():
        for fk_column, target in definition["foreign_keys"].items():
            target_table, target_column = target.split(".")
            assert target_table in tables, f"{table_name}.{fk_column} -> unknown table {target_table}"
            assert target_column in tables[target_table]["columns"]


def test_expected_relationships_exist():
    schema = SchemaLoader().load()
    tables = schema["tables"]
    assert tables["tbl_ord_item"]["foreign_keys"]["ord_id"] == "tbl_ord_hdr.ord_id"
    assert tables["tbl_ord_item"]["foreign_keys"]["product_id"] == "product.product_id"
    assert tables["review"]["foreign_keys"]["product_id"] == "product.product_id"
    assert tables["review"]["foreign_keys"]["customer_id"] == "customer.customer_id"
    assert tables["rfnd_log"]["foreign_keys"]["return_id"] == "return_req.return_id"
    assert tables["rfnd_log"]["foreign_keys"]["payment_id"] == "pay_trn.payment_id"
