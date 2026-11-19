"""Write the bundled synthetic datasets.

    uv run python scripts/generate_sample_data.py

Outputs (all synthetic, fixed seed, reproducible):
    data/sample/retail_synthetic.csv          the demo dataset
    data/fixtures/retail_holdout_monthly.csv  future months, used only to score forecasts
    data/fixtures/store_sales_minimal.csv     a table without cost/customer/price columns
"""

from __future__ import annotations

from pathlib import Path

from decisense.evaluation.synthetic import generate_minimal, generate_retail

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    retail = generate_retail()
    sample_dir = ROOT / "data" / "sample"
    fixture_dir = ROOT / "data" / "fixtures"
    sample_dir.mkdir(parents=True, exist_ok=True)
    fixture_dir.mkdir(parents=True, exist_ok=True)

    transactions = retail.transactions.copy()
    transactions["date"] = transactions["date"].dt.strftime("%Y-%m-%d")
    transactions.to_csv(sample_dir / "retail_synthetic.csv", index=False, lineterminator="\n")

    holdout = retail.holdout_monthly.copy()
    holdout["month"] = holdout["month"].dt.strftime("%Y-%m-%d")
    holdout.to_csv(fixture_dir / "retail_holdout_monthly.csv", index=False, lineterminator="\n")

    minimal = generate_minimal()
    minimal["month"] = minimal["month"].dt.strftime("%Y-%m-%d")
    minimal.to_csv(fixture_dir / "store_sales_minimal.csv", index=False, lineterminator="\n")

    print(f"retail_synthetic.csv: {len(transactions):,} rows")
    print(f"retail_holdout_monthly.csv: {len(holdout)} months")
    print(f"store_sales_minimal.csv: {len(minimal)} rows")


if __name__ == "__main__":
    main()
