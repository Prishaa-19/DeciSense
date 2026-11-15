"""Validation for free-form SQL before it reaches DuckDB.

`run_sql` is the only tool that accepts SQL text, and that text may come from a
language model. The guard works on the parsed syntax tree, never on the string:

    1. exactly one statement
    2. the statement is a query (SELECT / set operation / CTE ending in one)
    3. no data-modifying or administrative node anywhere in the tree
    4. the only table is `dataset` (CTE names defined in the query are allowed)
    5. no table functions and no file/system functions
    6. every column is a dataset column or an alias defined in the query
    7. a row limit is enforced

What is executed is SQL regenerated from the validated tree, not the caller's
string, so nothing the parser did not understand can slip through in a comment
or an unusual token.

This is defence in depth. The hard boundary is the connection itself, which
holds one table and has external access disabled (see storage/warehouse.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

TABLE_NAME = "dataset"
MAX_SQL_LENGTH = 4000
DIALECT = "duckdb"

_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Copy,
    exp.Command,
    exp.Set,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Use,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Into,
)
_FORBIDDEN_FUNCTION_PREFIXES = (
    "read_", "duckdb_", "pragma_", "sniff_", "parquet_", "iceberg_", "delta_", "postgres_",
    "sqlite_", "mysql_", "json_read", "st_read",
)  # fmt: skip
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "glob", "getenv", "query", "query_table", "current_setting", "sql_auto_complete",
        "which_secret", "system", "shell", "load", "install", "checkpoint", "force_checkpoint",
        "export_database", "import_database", "getvariable", "set_variable",
    }
)  # fmt: skip


class SqlRejectedError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ValidatedQuery:
    sql: str  # regenerated from the syntax tree, with the row limit applied
    row_limit: int  # the query returns at most this many rows (max_rows + 1, to detect truncation)


def _parse_error_text(exc: SqlglotError) -> str:
    """A plain one-line description. sqlglot's own message contains terminal colour codes."""
    errors = getattr(exc, "errors", None)
    if errors:
        first = errors[0]
        description = str(first.get("description") or "invalid syntax").rstrip(".")
        return f"{description} (line {first.get('line')}, column {first.get('col')})."
    return "invalid syntax."


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


def validate_select(sql: str, *, allowed_columns: set[str], max_rows: int) -> ValidatedQuery:
    text = sql.strip()
    if not text:
        raise SqlRejectedError("The query is empty.")
    if len(text) > MAX_SQL_LENGTH:
        raise SqlRejectedError(f"The query is longer than {MAX_SQL_LENGTH} characters.")

    try:
        statements = [s for s in sqlglot.parse(text, read=DIALECT) if s is not None]
    except SqlglotError as exc:
        raise SqlRejectedError(f"The query could not be parsed: {_parse_error_text(exc)}") from exc
    if len(statements) != 1:
        raise SqlRejectedError("Exactly one statement is allowed.")
    root = statements[0]
    if not isinstance(root, exp.Query):
        raise SqlRejectedError(
            f"Only SELECT queries are allowed (found {type(root).__name__.upper()})."
        )

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise SqlRejectedError(
                f"{type(node).__name__.upper()} is not allowed; the query must be read-only."
            )

    # --- names defined inside the query ---------------------------------------
    cte_names = {str(cte.alias).lower() for cte in root.find_all(exp.CTE) if cte.alias}
    table_aliases = {
        str(alias.name).lower() for alias in root.find_all(exp.TableAlias) if alias.name
    }
    column_aliases = {str(a.alias).lower() for a in root.find_all(exp.Alias) if a.alias}
    for alias in root.find_all(exp.TableAlias):
        column_aliases.update(str(c.name).lower() for c in alias.columns)

    # --- tables ----------------------------------------------------------------
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SqlRejectedError("Table functions are not allowed; the only table is `dataset`.")
        if table.db or table.catalog:
            raise SqlRejectedError("Schema-qualified tables are not allowed; use `dataset`.")
        name = str(table.name).lower()
        if name != TABLE_NAME and name not in cte_names:
            raise SqlRejectedError(f"Unknown table '{table.name}'. The only table is `dataset`.")

    # --- functions ---------------------------------------------------------------
    for function in root.find_all(exp.Func):
        name = _function_name(function)
        if name in _FORBIDDEN_FUNCTIONS or name.startswith(_FORBIDDEN_FUNCTION_PREFIXES):
            raise SqlRejectedError(f"The function '{name}' is not allowed.")

    # --- columns -----------------------------------------------------------------
    known_columns = {c.lower() for c in allowed_columns} | column_aliases
    known_qualifiers = {TABLE_NAME} | cte_names | table_aliases
    unknown: list[str] = []
    for column in root.find_all(exp.Column):
        if isinstance(column.this, exp.Star):
            continue
        qualifier = str(column.table).lower() if column.table else ""
        if qualifier and qualifier not in known_qualifiers:
            raise SqlRejectedError(f"Unknown table or alias '{column.table}'.")
        name = str(column.name).lower()
        if name not in known_columns and name not in unknown:
            unknown.append(name)
    if unknown:
        raise SqlRejectedError(
            "Unknown column(s): " + ", ".join(unknown) + ". Available columns: "
            + ", ".join(sorted(allowed_columns)) + "."
        )  # fmt: skip

    # --- row limit ---------------------------------------------------------------
    row_limit = max_rows + 1
    existing = root.args.get("limit")
    keep_existing = False
    if isinstance(existing, exp.Limit) and isinstance(existing.expression, exp.Literal):
        literal = existing.expression
        if not literal.is_string and str(literal.this).isdigit():
            keep_existing = int(str(literal.this)) <= max_rows
            if keep_existing:
                row_limit = int(str(literal.this))
    if not keep_existing:
        root = root.limit(row_limit)
    return ValidatedQuery(sql=root.sql(dialect=DIALECT), row_limit=row_limit)
