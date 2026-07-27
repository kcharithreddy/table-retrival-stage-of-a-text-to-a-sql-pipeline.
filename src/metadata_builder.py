"""Builds retrieval-friendly textual metadata for every table in the schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class TableMetadata:
    """Retrieval-friendly representation of a single table."""

    name: str
    text: str
    concepts: List[str] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)


class MetadataBuilder:
    """Converts the raw schema dictionary into per-table textual metadata.

    The generated text is what BM25 and dense retrieval will index, so it
    intentionally includes the table name, a natural-language description,
    column names, primary/foreign keys, and vetted business-concept aliases.
    """

    def __init__(self, schema: Dict[str, Any]) -> None:
        self.schema = schema

    def build_all(self) -> Dict[str, TableMetadata]:
        tables = self.schema["tables"]
        return {name: self._build_one(name, definition) for name, definition in tables.items()}

    def _build_one(self, name: str, definition: Dict[str, Any]) -> TableMetadata:
        description = definition.get("description", "")
        concepts = definition.get("concepts", [])
        columns = definition.get("columns", [])
        primary_key = definition.get("primary_key", "")
        foreign_keys = definition.get("foreign_keys", {})

        lines = [
            f"Table: {name}",
            f"Description: {description}",
        ]

        if concepts:
            lines.append(f"Concepts: {', '.join(concepts)}")

        if columns:
            lines.append(f"Columns: {', '.join(columns)}")

        if primary_key:
            lines.append(f"Primary key: {primary_key}")

        if foreign_keys:
            fk_lines = [f"{col} references {target}" for col, target in foreign_keys.items()]
            lines.append("Relationships: " + "; ".join(fk_lines))

        text = "\n".join(lines)
        return TableMetadata(name=name, text=text, concepts=concepts, columns=columns)
