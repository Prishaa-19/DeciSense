"""Parsing, normalization, type inference, profiling and the metric catalog."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from decisense.common.errors import UploadRejectedError, UploadTooLargeError
from decisense.contracts.dataset import ColumnKind, ColumnRole
from decisense.ingestion.normalize import normalize_column_name, normalize_table
from decisense.ingestion.parser import parse_file
from decisense.ingestion.profiler import profile_table
from decisense.ingestion.service import safe_display_filename

LIMITS = {"max_bytes": 5_000_000, "max_rows": 100_000, "max_columns": 50}

MESSY_CSV = (
    "Order Date;Product Name;Net Sales ($);Qty;Discount %;Store Code;Notes;Empty\n"
    "13/01/2026;Widget;$1,200.50;3;10%;00123;  first order ;\n"
    "14/01/2026;Gadget;$300.00;1;0%;00124;second;\n"
    "15/01/2026;Widget;(50.00);1;5%;00123;refund;\n"
    "15/01/2026;Widget;(50.00);1;5%;00123;refund;\n"
)


def _profile(csv_text: str, filename: str = "data.csv"):  # type: ignore[no-untyped-def]
    parsed = parse_file(filename, csv_text.encode(), **LIMITS)
    table = normalize_table(parsed.frame)
    return parsed, table, profile_table(table.frame, table.original_names, table.warnings)


# --------------------------------------------------------------------------- parsing


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(UploadRejectedError, match="Unsupported file type"):
        parse_file("report.pdf", b"%PDF-1.4", **LIMITS)


def test_rejects_empty_file_and_header_only_file() -> None:
    with pytest.raises(UploadRejectedError, match="empty"):
        parse_file("a.csv", b"", **LIMITS)
    with pytest.raises(UploadRejectedError, match="no data rows"):
        parse_file("a.csv", b"a,b,c\n", **LIMITS)


def test_rejects_binary_content_with_csv_extension() -> None:
    with pytest.raises(UploadRejectedError, match="binary"):
        parse_file("a.csv", b"a,b\n\x00\x01\x02,3\n", **LIMITS)


def test_rejects_file_whose_content_does_not_match_extension() -> None:
    with pytest.raises(UploadRejectedError, match="not an Excel workbook"):
        parse_file("a.xlsx", b"a,b\n1,2\n", **LIMITS)
    with pytest.raises(UploadRejectedError, match="not a text file"):
        parse_file("a.csv", b"PK\x03\x04rest-of-zip", **LIMITS)


def test_rejects_corrupt_xlsx() -> None:
    with pytest.raises(UploadRejectedError, match="could not be read"):
        parse_file("a.xlsx", b"PK\x03\x04" + b"garbage" * 50, **LIMITS)


def test_rejects_ragged_csv() -> None:
    with pytest.raises(UploadRejectedError, match="malformed"):
        parse_file("a.csv", b"a,b\n1,2\n3,4,5,6\n", **LIMITS)


def test_enforces_size_row_and_column_limits() -> None:
    with pytest.raises(UploadTooLargeError):
        parse_file("a.csv", b"a,b\n1,2\n", max_bytes=3, max_rows=10, max_columns=10)
    with pytest.raises(UploadRejectedError, match="rows"):
        parse_file("a.csv", b"a\n1\n2\n3\n", max_bytes=1000, max_rows=2, max_columns=10)
    with pytest.raises(UploadRejectedError, match="columns"):
        parse_file("a.csv", b"a,b,c\n1,2,3\n", max_bytes=1000, max_rows=10, max_columns=2)


def test_parses_xlsx_and_notes_extra_sheets() -> None:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame(
            {"Date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "Revenue": [10.5, 20.0]}
        ).to_excel(writer, sheet_name="Sales", index=False)
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="Other", index=False)
    parsed = parse_file("book.xlsx", buffer.getvalue(), **LIMITS)
    assert parsed.file_type == "xlsx"
    assert parsed.frame.shape == (2, 2)
    assert any("2 sheets" in n for n in parsed.notes)
    table = normalize_table(parsed.frame)
    profile = profile_table(table.frame, table.original_names)
    assert profile.column("date").kind is ColumnKind.DATETIME  # type: ignore[union-attr]
    assert profile.column("revenue").numeric.sum == 30.5  # type: ignore[union-attr]


def test_decodes_windows_encoded_csv() -> None:
    parsed = parse_file("a.csv", "name,amount\nCafé,10\n".encode("cp1252"), **LIMITS)
    assert parsed.frame["name"].iloc[0] == "Café"
    assert any("cp1252" in n for n in parsed.notes)


# --------------------------------------------------------------------------- normalization


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Order Date", "order_date"),
        ("Net Sales ($)", "net_sales"),
        ("unitPrice", "unit_price"),
        ("  Region  ", "region"),
        ("2025 Total", "c_2025_total"),
        ("", "column_4"),
        ("Unnamed: 3", "column_4"),
        ("%%%", "column_4"),
    ],
)
def test_column_names_become_sql_safe(raw: str, expected: str) -> None:
    assert normalize_column_name(raw, 3) == expected


def test_duplicate_headers_are_disambiguated() -> None:
    table = normalize_table(pd.DataFrame([[1, 2, 3]], columns=["Sales", "sales", "SALES"]))
    assert list(table.frame.columns) == ["sales", "sales_2", "sales_3"]


def test_messy_file_is_typed_and_every_change_is_recorded() -> None:
    parsed, table, profile = _profile(MESSY_CSV)
    assert any("semicolon" in n for n in parsed.notes)

    cols = {c.name: c for c in profile.columns}
    assert "empty" not in cols  # dropped, and recorded below
    assert cols["order_date"].kind is ColumnKind.DATETIME
    assert cols["net_sales"].kind is ColumnKind.NUMERIC
    assert cols["qty"].dtype == "BIGINT"
    assert cols["discount"].kind is ColumnKind.NUMERIC
    # Leading zeros mean a code, not a number.
    assert cols["store_code"].kind is ColumnKind.CATEGORICAL
    assert table.frame["store_code"].tolist()[0] == "00123"

    # Exact values: $1,200.50 -> 1200.5 ; (50.00) -> -50.0 ; 10% -> 10
    assert table.frame["net_sales"].tolist() == [1200.5, 300.0, -50.0, -50.0]
    assert table.frame["discount"].tolist() == [10, 0, 5, 5]
    # 13/01 can only be day/month.
    assert table.frame["order_date"].iloc[0] == pd.Timestamp("2026-01-13")
    assert table.frame["notes"].iloc[0] == "first order"

    steps = {(t.step, t.column) for t in table.transformations}
    assert ("rename_column", "order_date") in steps
    assert ("drop_empty_column", "empty") in steps
    assert ("coerce_numeric", "net_sales") in steps
    assert ("coerce_numeric", "discount") in steps
    assert ("parse_dates", "order_date") in steps
    assert any(t.step == "trim_whitespace" and "notes" in t.detail for t in table.transformations)
    date_step = next(t for t in table.transformations if t.step == "parse_dates")
    assert "day/month/year" in date_step.detail

    assert profile.duplicate_row_count == 1
    assert any("duplicate" in w for w in profile.warnings)
    assert any("negative" in w for w in profile.warnings)


def test_ambiguous_day_month_order_is_flagged_not_hidden() -> None:
    _, table, profile = _profile("when,amount\n01/02/2026,5\n03/04/2026,6\n05/06/2026,7\n")
    assert table.frame["when"].iloc[0] == pd.Timestamp("2026-01-02")
    assert any("ambiguous" in w for w in profile.warnings)


def test_unparseable_numbers_become_missing_and_are_counted() -> None:
    rows = "\n".join(str(i) for i in range(99)) + "\noops\n"
    _, table, _ = _profile("amount\n" + rows)
    assert table.frame["amount"].isna().sum() == 1
    step = next(t for t in table.transformations if t.step == "coerce_numeric")
    assert "1 value(s) could not be read" in step.detail


def test_mostly_text_column_stays_text() -> None:
    _, table, profile = _profile("code\nA1\nB2\n33\nC4\n")
    assert profile.column("code").kind is ColumnKind.CATEGORICAL  # type: ignore[union-attr]
    assert not table.transformations


# --------------------------------------------------------------------------- profiling

RETAIL_CSV = (
    "date,order_id,customer_id,product_name,region,units,price,revenue,cost,promotion\n"
    "2026-01-01,O1,C1,Widget,North,2,10.0,20.0,12.0,0\n"
    "2026-01-02,O2,C2,Widget,South,1,10.0,10.0,6.0,0\n"
    "2026-01-03,O3,C1,Gadget,North,3,20.0,60.0,30.0,1\n"
    "2026-01-04,O4,C3,Gadget,,1,20.0,20.0,10.0,0\n"
)


def test_profile_statistics_are_exact() -> None:
    _, _, profile = _profile(RETAIL_CSV)
    assert profile.row_count == 4
    assert profile.column_count == 10
    assert profile.duplicate_row_count == 0

    revenue = profile.column("revenue")
    assert revenue is not None
    assert revenue.numeric is not None
    assert revenue.numeric.sum == 110.0
    assert revenue.numeric.mean == 27.5
    assert revenue.numeric.median == 20.0
    assert revenue.numeric.min == 10.0
    assert revenue.numeric.max == 60.0

    region = profile.column("region")
    assert region is not None
    assert region.missing_count == 1
    assert region.missing_pct == 25.0
    assert region.unique_count == 2
    assert [(v.value, v.count) for v in region.top_values] == [("North", 2), ("South", 1)]
    assert any("'region' is missing in 25%" in w for w in profile.warnings)

    assert profile.primary_date_column == "date"
    assert profile.date_range is not None
    assert profile.date_range.distinct_days == 4
    assert profile.date_range.inferred_grain == "day"


def test_roles_and_semantics_are_inferred() -> None:
    _, _, profile = _profile(RETAIL_CSV)
    roles = {c.name: c.role for c in profile.columns}
    assert roles["date"] is ColumnRole.DATE
    assert roles["order_id"] is ColumnRole.IDENTIFIER
    assert roles["customer_id"] is ColumnRole.IDENTIFIER
    assert roles["product_name"] is ColumnRole.DIMENSION
    assert roles["region"] is ColumnRole.DIMENSION
    assert roles["promotion"] is ColumnRole.DIMENSION  # 0/1 flag, not a quantity
    assert roles["revenue"] is ColumnRole.MEASURE
    assert profile.semantic == {
        "revenue": "revenue",
        "units": "units",
        "price": "price",
        "cost": "cost",
        "customer": "customer_id",
        "order": "order_id",
        "product": "product_name",
        "region": "region",
        "promotion": "promotion",
    }
    assert profile.potential_targets == ["revenue", "units"]


def test_metric_catalog_contains_only_what_the_columns_support() -> None:
    _, _, full = _profile(RETAIL_CSV)
    names = {m.name for m in full.metrics}
    assert {
        "revenue", "units", "cost", "gross_profit", "gross_margin", "average_price",
        "customer_count", "revenue_per_customer", "order_count", "average_order_value", "row_count",
    } <= names  # fmt: skip
    assert full.metric("revenue").expression == 'SUM("revenue")'  # type: ignore[union-attr]
    assert full.metric("gross_margin").additive is False  # type: ignore[union-attr]

    _, _, minimal = _profile(
        "month,store,sales,footfall\n2026-01-01,A,100,50\n2026-02-01,B,120,60\n"
    )
    minimal_names = {m.name for m in minimal.metrics}
    assert "revenue" in minimal_names  # 'sales' is recognised as revenue
    assert "total_footfall" in minimal_names
    # No cost, price, units or customer column -> these metrics do not exist.
    assert (
        not {"gross_profit", "gross_margin", "cost", "average_price", "customer_count"}
        & minimal_names
    )


def test_revenue_is_derived_from_price_and_units_when_absent_and_says_so() -> None:
    _, _, profile = _profile("date,units,price\n2026-01-01,2,10\n2026-01-02,3,5\n")
    revenue = profile.metric("revenue")
    assert revenue is not None
    assert revenue.expression == 'SUM("price" * "units")'
    assert "No revenue column" in revenue.description


def test_dataset_without_dates_warns_that_time_analysis_is_unavailable() -> None:
    _, _, profile = _profile("store,sales\nA,1\nB,2\n")
    assert profile.primary_date_column is None
    assert any("No date column" in w for w in profile.warnings)


# --------------------------------------------------------------------------- filenames


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.csv", "passwd.csv"),
        ("C:\\Users\\me\\sales 2026.xlsx", "sales 2026.xlsx"),
        ("we<ird>|name?.csv", "we_ird__name_.csv"),
        ("", "upload"),
    ],
)
def test_display_filenames_are_sanitised(raw: str, expected: str) -> None:
    assert safe_display_filename(raw) == expected


def test_xlsx_that_expands_implausibly_is_rejected_before_parsing() -> None:
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "xl/worksheets/sheet1.xml", b"\0" * (20 * 1024 * 1024)
        )  # compresses ~1000x
    with pytest.raises(UploadRejectedError, match="compression ratio"):
        parse_file("bomb.xlsx", buffer.getvalue(), **LIMITS)


def test_duckdb_connection_has_a_fixed_memory_limit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from decisense.storage.warehouse import open_dataset

    path = tmp_path / "t.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(path)
    with open_dataset(path, memory_limit="256MB") as con:
        limit = con.fetchone("SELECT current_setting('memory_limit')")
        assert limit is not None
        assert (
            str(limit[0])
            .replace(" ", "")
            .upper()
            .startswith(("256MB", "244.1MIB", "256.0MB", "244MIB"))
        )
        with pytest.raises(Exception, match=r"(?i)locked|cannot change"):
            con.fetchall("SET memory_limit = '64GB'")
