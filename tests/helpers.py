"""Test helpers: turn a DataFrame into an AnalysisContext over a real DuckDB table."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from decisense.analytics.context import AnalysisContext
from decisense.contracts.dataset import DatasetProfile
from decisense.ingestion.normalize import normalize_table
from decisense.ingestion.profiler import profile_table
from decisense.storage.warehouse import open_dataset


def write_table(
    frame: pd.DataFrame, directory: Path, name: str = "table"
) -> tuple[Path, DatasetProfile]:
    table = normalize_table(frame)
    profile = profile_table(table.frame, table.original_names, table.warnings)
    path = directory / f"{name}.parquet"
    table.frame.to_parquet(path, index=False)
    return path, profile


@contextmanager
def analysis_context(
    frame: pd.DataFrame, directory: Path, name: str = "table"
) -> Iterator[AnalysisContext]:
    path, profile = write_table(frame, directory, name)
    with open_dataset(path) as con:
        yield AnalysisContext(con=con, profile=profile, dataset_id=f"ds_{name}")


def tiny_sales() -> pd.DataFrame:
    """Six rows over two quarters. Every expected value in the tests is hand-computed from this.

    Q1 2026: revenue 200, units 25, cost 110      Q2 2026: revenue 160, units 22, cost 80
    """
    return pd.DataFrame(
        [
            ("2026-01-01", "A", "North", 10, 5.0, 50.0, 30.0, "c1"),
            ("2026-02-15", "A", "South", 10, 5.0, 50.0, 30.0, "c2"),
            ("2026-03-15", "B", "North", 5, 20.0, 100.0, 50.0, "c1"),
            ("2026-04-15", "A", "North", 8, 6.0, 48.0, 24.0, "c1"),
            ("2026-05-15", "A", "South", 12, 6.0, 72.0, 36.0, "c3"),
            ("2026-06-30", "B", "North", 2, 20.0, 40.0, 20.0, "c2"),
        ],
        columns=["date", "product", "region", "units", "price", "revenue", "cost", "customer_id"],
    ).assign(date=lambda f: pd.to_datetime(f["date"]))
