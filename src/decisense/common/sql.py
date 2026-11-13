"""Small SQL helpers shared by ingestion and analytics."""

from __future__ import annotations


def quote_ident(name: str) -> str:
    """Quote an identifier for DuckDB. Column names are validated before they get here."""
    return '"' + name.replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
