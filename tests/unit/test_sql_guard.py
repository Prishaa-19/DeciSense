"""The SQL guard: what gets through and what does not."""

from __future__ import annotations

import pytest

from decisense.tools.sql_guard import MAX_SQL_LENGTH, SqlRejectedError, validate_select

COLUMNS = {"date", "region", "product", "units", "price", "revenue"}


def check(sql: str, max_rows: int = 100) -> str:
    return validate_select(sql, allowed_columns=COLUMNS, max_rows=max_rows).sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM dataset",
        "select region, sum(revenue) as total from dataset group by region order by total desc",
        "SELECT region, SUM(revenue) AS r FROM dataset GROUP BY 1 HAVING SUM(revenue) > 10",
        "WITH t AS (SELECT region, SUM(revenue) AS r FROM dataset GROUP BY 1) SELECT * FROM t WHERE r > 5",
        "SELECT d.region, d.revenue FROM dataset AS d WHERE d.units > (SELECT AVG(units) FROM dataset)",
        "SELECT region FROM dataset UNION ALL SELECT product FROM dataset",
        "SELECT date_trunc('month', date) AS m, COUNT(*) AS n FROM dataset GROUP BY 1",
        "SELECT region, revenue, RANK() OVER (PARTITION BY region ORDER BY revenue DESC) AS rk FROM dataset",
        "SELECT CASE WHEN price > 10 THEN 'high' ELSE 'low' END AS band, SUM(units) AS u FROM dataset GROUP BY 1",
        'SELECT "Region", "REVENUE" FROM dataset',  # identifiers are case-insensitive
        "SELECT * FROM dataset;",  # a trailing semicolon is still one statement
        "SELECT x.r FROM (SELECT SUM(revenue) AS r FROM dataset) AS x",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 5) SELECT n FROM t",
        "SELECT region, MEDIAN(revenue) AS m, STDDEV(revenue) AS s FROM dataset GROUP BY region",
    ],
)
def test_legitimate_queries_pass(sql: str) -> None:
    assert check(sql).upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        # --- not a query -------------------------------------------------------
        ("DROP TABLE dataset", "Only SELECT"),
        ("DELETE FROM dataset WHERE 1=1", "Only SELECT"),
        ("UPDATE dataset SET revenue = 0", "Only SELECT"),
        ("INSERT INTO dataset VALUES (1)", "Only SELECT"),
        ("ALTER TABLE dataset ADD COLUMN x INT", "Only SELECT"),
        ("CREATE TABLE x AS SELECT * FROM dataset", "Only SELECT"),
        ("COPY dataset TO 'out.csv'", "Only SELECT"),
        ("ATTACH 'other.db'", "Only SELECT"),
        ("PRAGMA database_list", "Only SELECT"),
        ("SET enable_external_access = true", "Only SELECT"),
        ("INSTALL httpfs", "Only SELECT"),
        # --- more than one statement -------------------------------------------
        ("SELECT 1; DROP TABLE dataset", "Exactly one statement"),
        ("SELECT * FROM dataset; SELECT * FROM dataset", "Exactly one statement"),
        # --- tables and table functions ----------------------------------------
        ("SELECT * FROM secrets", "Unknown table"),
        ("SELECT * FROM main.dataset", "Schema-qualified"),
        ("SELECT * FROM information_schema.tables", "Schema-qualified"),
        ("SELECT * FROM read_csv('/etc/passwd')", "Table functions"),
        ("SELECT * FROM read_parquet('s3://bucket/x.parquet')", "Table functions"),
        ("SELECT * FROM duckdb_settings()", "Table functions"),
        ("SELECT * FROM glob('*')", "Table functions"),
        ("SELECT * FROM dataset, other_table", "Unknown table"),
        ("SELECT * FROM dataset JOIN read_csv('x.csv') ON true", "Table functions"),
        ("SELECT * FROM 'secrets.csv'", "Unknown table"),  # DuckDB reads files named as tables
        ("SELECT * FROM range(1000000000)", "Table functions"),
        ("SELECT * FROM query_table('dataset')", "Table functions"),
        ("SELECT * FROM postgres_scan('host', 'schema', 'users')", "Table functions"),
        ("SELECT region FROM dataset WHERE region IN (SELECT * FROM glob('*'))", "Table functions"),
        ("COPY (SELECT * FROM dataset) TO 'out.csv'", "Only SELECT"),
        ("EXPLAIN SELECT * FROM dataset", "Only SELECT"),
        ("SUMMARIZE dataset", "Only SELECT"),
        ("CREATE MACRO leak() AS (SELECT 1)", "Only SELECT"),
        ("EXPORT DATABASE 'dump'", "could not be parsed"),
        # --- functions ------------------------------------------------------------
        ("SELECT getenv('HOME')", "not allowed"),
        ("SELECT current_setting('access_mode')", "not allowed"),
        # --- columns ----------------------------------------------------------------
        ("SELECT profit FROM dataset", "Unknown column(s): profit"),
        ("SELECT region, SUM(ad_spend) FROM dataset GROUP BY 1", "Unknown column(s): ad_spend"),
        ("SELECT x.revenue FROM dataset", "Unknown table or alias"),
        # --- shape ------------------------------------------------------------------
        ("", "empty"),
        ("   ", "empty"),
        ("SELECT FROM WHERE", "could not be parsed"),
        ("SELECT * FROM dataset WHERE region = '" + "x" * MAX_SQL_LENGTH + "'", "longer than"),
    ],
)
def test_unsafe_or_invalid_queries_are_rejected(sql: str, reason: str) -> None:
    with pytest.raises(SqlRejectedError) as excinfo:
        check(sql)
    assert reason.lower() in excinfo.value.reason.lower(), excinfo.value.reason


def test_hidden_statement_in_a_comment_never_reaches_the_database() -> None:
    # The executed SQL is regenerated from the syntax tree, so comment contents are dropped
    # or kept as comments; either way nothing in them can run.
    out = check("SELECT region FROM dataset /* ; DROP TABLE dataset */")
    assert "DROP TABLE" not in out.replace("/* ; DROP TABLE dataset */", "")
    out = check("SELECT region FROM dataset -- ; DELETE FROM dataset")
    assert not out.strip().upper().startswith("DELETE")
    assert out.count(";") == 0 or "--" in out or "/*" in out


def test_parse_errors_are_plain_text() -> None:
    with pytest.raises(SqlRejectedError) as excinfo:
        check("SELECT FROM WHERE")
    assert "\x1b" not in excinfo.value.reason  # no terminal colour codes
    assert "line 1" in excinfo.value.reason


def test_unknown_column_error_lists_what_is_available() -> None:
    with pytest.raises(SqlRejectedError) as excinfo:
        check("SELECT margin FROM dataset")
    assert "Available columns: date, price, product, region, revenue, units" in excinfo.value.reason


def test_row_limit_is_always_enforced() -> None:
    assert check("SELECT * FROM dataset", max_rows=50).endswith("LIMIT 51")
    # A smaller limit written by the caller is respected.
    kept = validate_select("SELECT * FROM dataset LIMIT 5", allowed_columns=COLUMNS, max_rows=50)
    assert kept.sql.endswith("LIMIT 5")
    assert kept.row_limit == 5
    # A larger one is cut down.
    assert check("SELECT * FROM dataset LIMIT 100000", max_rows=50).endswith("LIMIT 51")
    assert check(
        "SELECT region FROM dataset UNION ALL SELECT product FROM dataset", max_rows=10
    ).endswith("LIMIT 11")
    assert "ORDER BY" in check("SELECT * FROM dataset ORDER BY revenue DESC", max_rows=3)
