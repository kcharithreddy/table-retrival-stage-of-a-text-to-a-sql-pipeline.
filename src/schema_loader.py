"""Loads and validates the canonical database schema from data/schema.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "data" / "schema.json"


class SchemaLoadError(Exception):
    """Raised when the schema file is missing or malformed."""


class SchemaLoader:
    """Loads the canonical e-commerce schema and performs basic validation."""

    def __init__(self, schema_path: Path | str = DEFAULT_SCHEMA_PATH) -> None:
        self.schema_path = Path(schema_path)

    def load(self) -> Dict[str, Any]:
        """Load schema.json and return it as a Python dictionary.

        Raises:
            SchemaLoadError: if the file does not exist or is invalid JSON,
                or fails basic structural validation.
        """
        if not self.schema_path.exists():
            raise SchemaLoadError(f"Schema file not found: {self.schema_path}")

        try:
            with self.schema_path.open("r", encoding="utf-8") as f:
                schema = json.load(f)
        except json.JSONDecodeError as exc:
            raise SchemaLoadError(f"Invalid JSON in schema file: {exc}") from exc

        self._validate(schema)
        return schema

    @staticmethod
    def _validate(schema: Dict[str, Any]) -> None:
        if "tables" not in schema or not isinstance(schema["tables"], dict):
            raise SchemaLoadError("Schema must contain a top-level 'tables' object.")

        tables = schema["tables"]
        if not tables:
            raise SchemaLoadError("Schema contains no tables.")

        for table_name, table_def in tables.items():
            for required_field in ("columns", "primary_key", "foreign_keys"):
                if required_field not in table_def:
                    raise SchemaLoadError(
                        f"Table '{table_name}' is missing required field '{required_field}'."
                    )

            for fk_column, target in table_def["foreign_keys"].items():
                target_table = target.split(".")[0]
                if target_table not in tables:
                    raise SchemaLoadError(
                        f"Table '{table_name}' has foreign key '{fk_column}' "
                        f"referencing unknown table '{target_table}'."
                    )
