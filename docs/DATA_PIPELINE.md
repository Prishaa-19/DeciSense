# DeciSense — Data Pipeline

From uploaded bytes to a table that analytics can query, and what the system learns about it on the way.

```text
bytes ─► validate ─► parse ─► normalize headers ─► infer types ─► profile ─► roles + semantics ─► metric catalog
                                                                    │
                                     raw file + typed Parquet ──────┴──► object store
                                     DatasetMeta (profile, transformations, content hash) ──► metadata DB
```

Code: `src/decisense/ingestion/` (parser, normalize, profiler, semantics, service).

## 1. Validation (`parser.py`)

- Extension must be `.csv` or `.xlsx`. The content must agree with it: a zip signature for XLSX, text for CSV, and the legacy `.xls` OLE format is refused with advice.
- Size is limited before parsing: the HTTP layer stops reading past `MAX_UPLOAD_MB` and checks `Content-Length`.
- XLSX archives are checked for implausible expansion (total size, member count, per-member compression ratio) before parsing. A "zip bomb" is rejected.
- CSV encoding: a UTF-16 BOM, then UTF-8, then cp1252, then latin-1. A non-UTF-8 file is noted.
- The CSV delimiter is sniffed (`,` `;` tab `|`). Ragged rows are rejected as malformed rather than silently realigned.
- Limits on rows (`max_rows`) and columns (`max_columns`). Empty files and header-only files are rejected with a message a business user can act on.
- The user's filename is sanitised for display and never used to build a path.

## 2. Normalisation and types (`normalize.py`)

Every change is recorded as a `Transformation` and shown on the dataset page.

| Step | Rule |
|---|---|
| Headers | `"Net Sales ($)"` → `net_sales`; camelCase split; duplicates suffixed; blank or `Unnamed` → `column_N`. The original header is kept. |
| Empty columns and rows | Dropped and listed |
| Whitespace | Trimmed from text values; the affected columns are listed |
| Numbers in text | Read as numbers if at least 98% of values parse after removing currency symbols, thousands separators and `%`. `(50.00)` is read as −50. Values that do not parse become missing and are counted. |
| Codes | A column with leading-zero values (`00123`) or long digit strings stays text: it is an identifier, not a quantity |
| Dates | ISO first, then `YYYY/MM/DD`, then `D/M/Y` or `M/D/Y` decided from the data. A value above 12 settles the order; if every value is ambiguous, month/day is assumed and a warning says so. Month-name dates are also read. |

## 3. Profile (`profiler.py`)

Per column: kind, storage type, non-null and missing counts, distinct count, numeric statistics (min, max, mean, median, std, quartiles, sum, zero and negative counts), top ten values for dimensions, and date range. Per table: row and column counts, exact-duplicate rows, primary date column, date coverage and grain. Warnings cover columns missing in 20% or more of rows, constant columns, duplicate rows, negative revenue or units, and the absence of any date column.

**Grain** is `day` or `week` from the typical gap between dates, and `month`/`quarter`/`year` only if there is exactly one date stamp per such period. A monthly table therefore covers its whole last month: a row stamped `2026-06-01` covers June.

## 4. Roles, meaning and the metric catalog (`semantics.py`)

- **Roles:** measure, dimension, date, identifier or other, from type, name and cardinality. `customer_id` is an identifier; a numeric column holding only 0 and 1 is a dimension (a flag); a near-unique integer column is a row key.
- **Meaning:** columns are mapped to business concepts (revenue, units, price, cost, profit, customer, order, product, category, region, channel, promotion), exact names first, then keywords.
- **Metric catalog:** only metrics the columns support. Revenue (or price × units when no revenue column exists, and the description says so), units, cost (per-unit cost multiplied by units when the name says "unit"), gross profit, gross margin, average selling price, active customers, revenue per customer, orders, average order value, row count, and a generic total or average for every other measure. Each entry has a SQL expression built from validated column names, a unit, and whether it is additive. Tools accept metric names from this catalog and nothing else.

## 5. Storage

- The raw upload and the typed table (Parquet) go to the object store under keys `datasets/{id}/raw.{ext}` and `datasets/{id}/table.parquet`. The local implementation refuses any key that could escape its root.
- `DatasetMeta` (profile, transformations, SHA-256 content hash, owner, synthetic flag) goes to the metadata database.
- The content hash is the dataset's version and is recorded in every tool call's provenance. Uploading identical bytes returns the existing dataset.

## 6. Query time (`storage/warehouse.py`)

Each tool call opens a new in-memory DuckDB, loads the Parquet into a table named `dataset`, then disables external access and locks the configuration. A memory limit is fixed when the connection is created, and a timer interrupts any query that exceeds the tool timeout. Every query the connection runs is recorded and becomes part of the evidence.

## 7. The synthetic data

`scripts/generate_sample_data.py` writes `data/sample/retail_synthetic.csv`: 51,245 transactions over 2024-01 to 2026-09, 20 products in 4 categories, 4 regions, 2 channels and about 1,200 customers, from a fixed seed. Its planted effects are:

- a Q3 2026 decline concentrated in Electronics, and especially in the West;
- known per-product price elasticities;
- promotional weeks;
- one spike week and one channel outage week;
- trend and yearly seasonality;
- customers who join and leave.

The following three months are written separately to `data/fixtures/retail_holdout_monthly.csv` and used only to score forecasts. `data/fixtures/store_sales_minimal.csv` is a small table without cost, price, units or customer columns, used to test refusals. All of it is synthetic.
