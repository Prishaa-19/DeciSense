"""The analytics engine must find the effects that were deliberately planted in the
synthetic retail data, and its numbers must match an independent pandas calculation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decisense.analytics.anomalies import detect_anomalies
from decisense.analytics.context import AnalysisContext
from decisense.analytics.decomposition import decompose_change
from decisense.analytics.elasticity import calculate_elasticity
from decisense.analytics.forecasting import forecast_metric
from decisense.analytics.kpi import calculate_kpi, compare_periods
from decisense.analytics.performance import analyze_dimension_performance
from decisense.analytics.segmentation import segment_customers
from decisense.contracts.tools import (
    CalculateKpiInput,
    ComparePeriodsInput,
    DecompositionInput,
    DetectAnomaliesInput,
    DimensionPerformanceInput,
    ElasticityInput,
    ForecastInput,
    SegmentCustomersInput,
)
from decisense.evaluation.synthetic import SyntheticRetail, generate_retail
from tests.helpers import analysis_context

DS = "ds_retail"


@pytest.fixture(scope="module")
def retail() -> SyntheticRetail:
    return generate_retail()


@pytest.fixture(scope="module")
def ctx(
    retail: SyntheticRetail, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[AnalysisContext]:
    with analysis_context(
        retail.transactions, tmp_path_factory.mktemp("retail"), "retail"
    ) as context:
        yield context


def _quarter(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    return frame.loc[frame["date"].dt.to_period("Q").astype(str) == label]


def test_generator_is_reproducible_and_matches_the_committed_sample(
    retail: SyntheticRetail,
) -> None:
    again = generate_retail()
    pd.testing.assert_frame_equal(retail.transactions, again.transactions)
    committed = Path(__file__).resolve().parents[2] / "data" / "sample" / "retail_synthetic.csv"
    on_disk = pd.read_csv(committed)
    assert len(on_disk) == len(retail.transactions)
    assert on_disk["revenue"].sum() == pytest.approx(retail.transactions["revenue"].sum(), abs=0.01)


def test_totals_match_an_independent_pandas_calculation(
    retail: SyntheticRetail, ctx: AnalysisContext
) -> None:
    frame = retail.transactions
    year = frame.loc[frame["date"].dt.year == 2025]
    expected = {
        "revenue": year["revenue"].sum(),
        "units": year["units"].sum(),
        "gross_profit": year["revenue"].sum() - year["cost"].sum(),
        "gross_margin": 100 * (year["revenue"].sum() - year["cost"].sum()) / year["revenue"].sum(),
        "average_price": year["revenue"].sum() / year["units"].sum(),
        "customer_count": year["customer_id"].nunique(),
        "order_count": year["order_id"].nunique(),
    }
    for metric, value in expected.items():
        out = calculate_kpi(ctx, CalculateKpiInput(dataset_id=DS, metric=metric, period="2025"))
        assert out.value == pytest.approx(value, abs=0.01), metric


def test_q3_decline_matches_pandas_and_is_attributed_to_the_planted_driver(
    retail: SyntheticRetail, ctx: AnalysisContext
) -> None:
    frame, truth = retail.transactions, retail.truth
    q3, q2 = _quarter(frame, "2026Q3")["revenue"].sum(), _quarter(frame, "2026Q2")["revenue"].sum()

    compared = compare_periods(
        ctx,
        ComparePeriodsInput(
            dataset_id=DS, metric="revenue", current_period="2026-Q3", comparison_period="2026-Q2"
        ),
    )
    assert compared.current_value == pytest.approx(q3, abs=0.01)
    assert compared.comparison_value == pytest.approx(q2, abs=0.01)
    assert compared.percentage_change == pytest.approx(100 * (q3 - q2) / q2, abs=1e-3)
    assert compared.direction == "down"
    assert compared.percentage_change < -5  # the planted decline is material

    out = decompose_change(
        ctx,
        DecompositionInput(dataset_id=DS, current_period="2026-Q3", comparison_period="2026-Q2"),
    )
    by_dimension = {d.dimension: d for d in out.by_dimension}
    top_category = by_dimension["category"].contributors[0]
    top_region = by_dimension["region"].contributors[0]
    assert top_category.member == truth.decline_category
    assert top_category.contribution_pct is not None
    assert top_category.contribution_pct > 75
    assert top_region.member == truth.decline_region
    assert top_region.contribution_pct is not None
    assert top_region.contribution_pct > 40
    # Every listed product among the top decliners belongs to the planted category.
    electronics = set(frame.loc[frame["category"] == truth.decline_category, "product_name"])
    assert {c.member for c in by_dimension["product_name"].contributors[:3]} <= electronics

    # Independent check of one member's numbers.
    expected_change = (
        _quarter(frame, "2026Q3").query("category == 'Electronics'")["revenue"].sum()
        - _quarter(frame, "2026Q2").query("category == 'Electronics'")["revenue"].sum()
    )
    assert top_category.absolute_change == pytest.approx(expected_change, abs=0.01)

    # The decline was planted as lost demand, not as a price cut.
    pvm = out.price_volume
    assert pvm is not None
    assert pvm.volume_effect + pvm.mix_effect + pvm.price_effect == pytest.approx(
        out.total_change, abs=0.05
    )
    assert pvm.volume_effect + pvm.mix_effect < 0
    assert abs(pvm.price_effect) < 0.15 * abs(out.total_change)


def test_both_planted_weeks_are_flagged_and_nothing_else(
    retail: SyntheticRetail, ctx: AnalysisContext
) -> None:
    truth = retail.truth
    out = detect_anomalies(
        ctx, DetectAnomaliesInput(dataset_id=DS, metric="revenue", grain="week", method="rolling")
    )
    found = {a.label: a.direction for a in out.anomalies}
    assert found == {
        truth.spike_week_start.isoformat(): "high",
        truth.outage_week_start.isoformat(): "low",
    }
    # The outage hit one channel only; filtering to it makes the drop far more pronounced.
    online = detect_anomalies(
        ctx,
        DetectAnomaliesInput(
            dataset_id=DS,
            metric="revenue",
            grain="week",
            filters=[{"column": "channel", "value": truth.outage_channel}],  # type: ignore[list-item]
        ),
    )
    outage = next(a for a in online.anomalies if a.label == truth.outage_week_start.isoformat())
    overall = next(a for a in out.anomalies if a.label == truth.outage_week_start.isoformat())
    assert abs(outage.score) > abs(overall.score)


def test_forecast_beats_naive_on_months_the_system_never_saw(
    retail: SyntheticRetail, ctx: AnalysisContext
) -> None:
    out = forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue", horizon=3))
    actual = retail.holdout_monthly["revenue"].to_numpy()
    assert [p.label for p in out.forecast] == ["2026-10", "2026-11", "2026-12"]
    predicted = np.array([p.value for p in out.forecast])
    naive = np.full(3, out.history[-1].value)
    mae_model = float(np.abs(predicted - actual).mean())
    mae_naive = float(np.abs(naive - actual).mean())
    assert mae_model < mae_naive
    assert out.skill_vs_naive_pct is not None
    assert out.skill_vs_naive_pct > 0
    assert out.n_history == 33
    assert out.excluded_partial_period is None
    assert {row.status for row in out.backtests} == {"ok"}
    # At least two of three actuals fall inside the 95% interval.
    inside = sum(p.lower_95 <= a <= p.upper_95 for p, a in zip(out.forecast, actual, strict=True))
    assert inside >= 2


def test_elasticity_interval_contains_the_planted_average(
    retail: SyntheticRetail, ctx: AnalysisContext
) -> None:
    out = calculate_elasticity(ctx, ElasticityInput(dataset_id=DS, top_n=30))
    planted = retail.truth.elasticities
    planted_mean = float(np.mean(list(planted.values())))
    assert out.ci_low <= planted_mean <= out.ci_high
    assert out.p_value < 0.001
    assert out.n_entities == 20
    assert out.interpretation != "not_significant"
    # Per-product estimates are noisier, but should track the planted values.
    estimated = {e.entity: e.elasticity for e in out.by_entity}
    assert len(estimated) == 20
    names = sorted(estimated)
    correlation = np.corrcoef([estimated[n] for n in names], [planted[n] for n in names])[0, 1]
    assert correlation > 0.6
    assert np.mean([abs(estimated[n] - planted[n]) for n in names]) < 0.5


def test_ranking_and_segmentation_are_internally_consistent(ctx: AnalysisContext) -> None:
    ranking = analyze_dimension_performance(
        ctx, DimensionPerformanceInput(dataset_id=DS, dimension="product_name", top_n=50)
    )
    assert ranking.current_period.label == "2026-Q3"
    assert ranking.comparison_period.label == "2025-Q3"  # year over year, not vs a different season
    assert ranking.member_count == 20
    assert sum(m.share for m in ranking.members) == pytest.approx(1.0, abs=1e-4)
    assert [m.rank for m in ranking.members] == list(range(1, 21))
    assert [m.score for m in ranking.members] == sorted(
        (m.score for m in ranking.members), reverse=True
    )
    assert sum(ranking.score_weights.values()) == pytest.approx(1.0, abs=1e-3)

    segments = segment_customers(ctx, SegmentCustomersInput(dataset_id=DS))
    assert sum(s.customer_count for s in segments.segments) == segments.customer_count
    assert sum(s.value_share for s in segments.segments) == pytest.approx(1.0, abs=1e-4)
    assert segments.top_decile_value_share > 0.3  # activity was generated to be skewed


def test_results_are_identical_when_run_twice(ctx: AnalysisContext) -> None:
    def run() -> list[str]:
        return [
            decompose_change(
                ctx,
                DecompositionInput(
                    dataset_id=DS, current_period="2026-Q3", comparison_period="2026-Q2"
                ),
            ).model_dump_json(),
            forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue")).model_dump_json(),
            calculate_elasticity(ctx, ElasticityInput(dataset_id=DS)).model_dump_json(),
            segment_customers(ctx, SegmentCustomersInput(dataset_id=DS)).model_dump_json(),
        ]

    assert run() == run()
