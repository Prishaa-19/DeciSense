"""Test helpers: turn a DataFrame into an AnalysisContext over a real DuckDB table."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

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


def small_retail(seed: int = 3) -> pd.DataFrame:
    """Two years of weekly sales for 3 products x 2 regions and 40 customers.

    Large enough for every tool (forecast, anomalies, segmentation, elasticity, regression)
    to run, small enough to be fast. Prices move between three levels so elasticity is
    identifiable; the generating elasticity is -1.2.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2024-01-01", "2025-12-29", freq="W-MON")
    products = [
        ("Alpha", "Hardware", 20.0, 0.6),
        ("Beta", "Hardware", 50.0, 0.7),
        ("Gamma", "Software", 80.0, 0.3),
    ]
    rows = []
    order = 0
    for w, week in enumerate(weeks):
        for p, (name, category, base_price, cost_ratio) in enumerate(products):
            for r, region in enumerate(("North", "South")):
                price = round(base_price * (1 + 0.1 * (((w // 4) + p) % 3 - 1)), 2)
                season = 1 + 0.2 * np.sin(2 * np.pi * week.month / 12)
                demand = 40 * season * (price / base_price) ** -1.2 * (1.2 if r == 0 else 0.8)
                units = max(1, round(demand + rng.normal(0, 2)))
                order += 1
                rows.append(
                    {
                        "date": week,
                        "order_id": f"O{order:05d}",
                        "customer_id": f"C{(w * 7 + p * 3 + r) % 40:03d}",
                        "product": name,
                        "category": category,
                        "region": region,
                        "units": units,
                        "price": price,
                        "revenue": round(units * price, 2),
                        "cost": round(units * base_price * cost_ratio, 2),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- full pipeline


class PipelineEnv:
    """An application context with one ingested dataset and an open session."""

    def __init__(self, ctx: Any, dataset_id: str, session_id: str) -> None:
        self.ctx = ctx
        self.dataset_id = dataset_id
        self.session_id = session_id

    @property
    def dataset(self) -> Any:
        stored = self.ctx.datasets.get(self.dataset_id)
        assert stored is not None
        return stored.meta

    def run(self, question: str, llm: Any = None, **settings: Any) -> tuple[Any, list[Any]]:
        """Run one question through the whole graph. Returns (record, evidence)."""
        import asyncio

        from decisense.common.clock import utcnow
        from decisense.common.ids import new_id
        from decisense.contracts.analysis import AnalysisRecord, AnalysisStatus
        from decisense.orchestration.runner import AnalysisRunner

        record = AnalysisRecord(
            id=new_id("an"), session_id=self.session_id, dataset_id=self.dataset_id,
            question=question, status=AnalysisStatus.QUEUED, created_at=utcnow(),
        )  # fmt: skip
        self.ctx.analyses.create(record, owner="anonymous")
        runner = AnalysisRunner(
            settings=self.ctx.settings.model_copy(update=settings),
            executor=self.ctx.executor,
            datasets=self.ctx.datasets,
            analyses=self.ctx.analyses,
            llm=llm,
        )
        done = asyncio.run(runner.run(record.id))
        assert done is not None
        return done, self.ctx.analyses.list_evidence(done.id)


def make_env(directory: Path, csv: bytes, name: str = "dataset", **settings: Any) -> PipelineEnv:
    from decisense.api.context import build_context
    from decisense.common.config import Settings

    values: dict[str, Any] = {
        "app_env": "test",
        "database_url": f"sqlite:///{(directory / 'meta.db').as_posix()}",
        "storage_root": directory / "objects",
        "log_level": "WARNING",
        **settings,
    }
    ctx = build_context(Settings(_env_file=None, **values), llm=None, inline_jobs=True)  # type: ignore[arg-type]
    meta = ctx.ingestion.ingest(filename=f"{name}.csv", data=csv, owner="anonymous", name=name)
    session_id = ctx.sessions.create(owner="anonymous", dataset_id=meta.id, title="test")
    return PipelineEnv(ctx, meta.id, session_id)
