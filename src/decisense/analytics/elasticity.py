"""Price elasticity of demand from observational data.

Specification, with several entities (products):

    log(Q_et) = a_e + g_t + b * log(P_et) + e_et

    a_e  entity fixed effect  - removes "expensive products sell fewer units"
    g_t  period fixed effect  - removes seasonality and trend common to all entities
    b    elasticity           - identified from each entity's own price changes

With a single series there are no entities to difference against, so the
controls are a linear trend and (given two years of data) month-of-year effects.

This is an estimated association. Prices are not set at random, so `b` is not a
causal effect, and the output always says so.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm

from decisense.analytics.context import AnalysisContext, req, to_date
from decisense.analytics.errors import insufficient_data
from decisense.analytics.periods import bucket_end
from decisense.common.sql import quote_ident as q
from decisense.contracts.tools import ElasticityInput, ElasticityOutput, EntityElasticity

MIN_OBS = 30
MIN_ENTITY_OBS = 12
MAX_ENTITIES = 200
MIN_PRICE_RANGE_PCT = 1.0
CAUSAL_WARNING = (
    "This is an estimated statistical association from historical data, not a proven causal "
    "effect. Prices were not changed at random: promotions, seasonality, competitor actions and "
    "stock levels can move price and demand together. Confirm with a controlled price test "
    "before acting on it."
)


def _fit(y: np.ndarray, x: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    design = sm.add_constant(x.astype(float), has_constant="add")
    return sm.OLS(y, design).fit(cov_type="HC1")


def _identified(log_p: pd.Series, *fixed_effects: pd.DataFrame) -> bool:
    """True if log(price) still varies after the fixed effects are removed."""
    design = sm.add_constant(pd.concat(fixed_effects, axis=1), has_constant="add").to_numpy()
    target = log_p.to_numpy(dtype=float)
    fitted = design @ np.linalg.lstsq(design, target, rcond=None)[0]
    residual_variance = float(np.var(target - fitted))
    return residual_variance > 1e-8 * max(float(np.var(target)), 1e-12)


def _per_entity_estimates(
    frame: pd.DataFrame,
    entity_dummies: pd.DataFrame,
    period_dummies: pd.DataFrame | None,
    range_pct: pd.Series,
) -> list[EntityElasticity]:
    """One elasticity per entity, most price-sensitive first.

    When period effects are usable, all entities are fitted in one model in which each has
    its own price slope but seasonality and trend are shared. That is far less noisy than
    fitting each entity alone. Otherwise each entity is fitted separately with a trend.
    """
    eligible: dict[str, tuple[int, int]] = {}
    for name, part in frame.groupby("entity", sort=True):
        distinct_prices = int(part["price"].round(2).nunique())
        if len(part) >= MIN_ENTITY_OBS and distinct_prices >= 3:
            eligible[str(name)] = (len(part), distinct_prices)
    if not eligible:
        return []

    estimates: dict[str, tuple[float, float, float]] = {}
    if period_dummies is not None:
        slopes = pd.DataFrame(
            {
                f"slope::{name}": np.where(frame["entity"] == name, frame["log_p"], 0.0)
                for name in eligible
            },
            index=frame.index,
        )
        rest = ~frame["entity"].isin(list(eligible))
        if rest.any():
            slopes["slope::(other)"] = np.where(rest, frame["log_p"], 0.0)
        design = pd.concat([slopes, entity_dummies, period_dummies], axis=1)
        if len(frame) - design.shape[1] - 1 >= 10:
            fit = _fit(frame["log_q"].to_numpy(), design)
            for name in eligible:
                key = f"slope::{name}"
                estimates[name] = (
                    float(fit.params[key]),
                    float(fit.bse[key]),
                    float(fit.pvalues[key]),
                )
    if not estimates:
        for name in eligible:
            part = frame.loc[frame["entity"] == name]
            controls = _time_controls(part["bucket"])
            if len(part) < 40:
                controls = controls[["trend"]]
            design = pd.concat([part[["log_p"]], controls], axis=1)
            if len(part) - design.shape[1] - 1 < 5:
                continue
            fit = _fit(part["log_q"].to_numpy(), design)
            estimates[name] = (
                float(fit.params["log_p"]),
                float(fit.bse["log_p"]),
                float(fit.pvalues["log_p"]),
            )

    result = [
        EntityElasticity(
            entity=name,
            elasticity=req(beta),
            std_error=req(se),
            p_value=req(p, 6),
            n_obs=eligible[name][0],
            distinct_prices=eligible[name][1],
            price_range_pct=req(range_pct.loc[name], 2),
        )
        for name, (beta, se, p) in estimates.items()
    ]
    result.sort(key=lambda e: (e.elasticity, e.entity))
    return result


def _time_controls(buckets: pd.Series) -> pd.DataFrame:
    """Trend, plus month-of-year effects when at least two years are covered."""
    ordinal = buckets.map(lambda d: d.toordinal()).astype(float)
    controls = pd.DataFrame({"trend": (ordinal - ordinal.min()) / 365.25}, index=buckets.index)
    months = buckets.map(lambda d: d.month)
    if (ordinal.max() - ordinal.min()) >= 730 and months.nunique() == 12:
        dummies = pd.get_dummies(months, prefix="month", drop_first=True, dtype=float)
        controls = pd.concat([controls, dummies], axis=1)
    return controls


def calculate_elasticity(ctx: AnalysisContext, args: ElasticityInput) -> ElasticityOutput:
    semantic = ctx.profile.semantic
    quantity = args.quantity_column or semantic.get("units")
    if quantity is None:
        raise insufficient_data(
            "The dataset has no units/quantity column, so demand cannot be measured."
        )
    ctx.numeric_column(quantity)

    price_column = args.price_column or semantic.get("price")
    revenue = semantic.get("revenue")
    if price_column is not None:
        ctx.numeric_column(price_column)
        price_sql = f"SUM({q(price_column)} * {q(quantity)}) / NULLIF(SUM({q(quantity)}), 0)"
        price_name = price_column
    elif revenue is not None:
        price_sql = f"SUM({q(revenue)}) / NULLIF(SUM({q(quantity)}), 0)"
        price_name = f"{revenue} / {quantity}"
    else:
        raise insufficient_data(
            "The dataset has neither a price column nor revenue to derive a price from."
        )

    entity = args.entity_column or semantic.get("product")
    if entity is not None:
        ctx.column(entity)
    entity_sql = ctx.group_expr(entity) if entity else "'all'"

    where, params = ctx.where(None, args.filters)
    rows = ctx.con.fetchall(
        f"SELECT {entity_sql} AS entity, "
        f"CAST(date_trunc('{args.grain}', {ctx.date_expr()}) AS DATE) AS bucket, "
        f"SUM({q(quantity)}) AS quantity, {price_sql} AS price "
        f"FROM dataset{where} GROUP BY 1, 2 ORDER BY 1, 2",
        params,
    )
    frame = pd.DataFrame(rows, columns=["entity", "bucket", "quantity", "price"])
    frame["bucket"] = frame["bucket"].map(to_date)
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")

    notes: list[str] = []
    # Incomplete first/last buckets understate quantity; leave them out.
    complete = (frame["bucket"] >= ctx.data_start) & (
        frame["bucket"].map(lambda d: bucket_end(d, args.grain)) <= ctx.data_end
    )
    frame = frame.loc[complete & (frame["quantity"] > 0) & (frame["price"] > 0)].reset_index(
        drop=True
    )
    if len(frame) < MIN_OBS:
        raise insufficient_data(
            f"Elasticity needs at least {MIN_OBS} {args.grain}ly observations with sales; "
            f"{len(frame)} are available.",
            observations=len(frame),
        )

    # Each entity adds a fixed effect and a slope. Past a few hundred the model becomes slow
    # and the long tail contributes almost no information, so keep the largest sellers.
    entity_count = int(frame["entity"].nunique())
    if entity_count > MAX_ENTITIES:
        totals = frame.groupby("entity")["quantity"].sum().reset_index()
        totals = totals.sort_values(["quantity", "entity"], ascending=[False, True])
        keep = set(totals["entity"].head(MAX_ENTITIES))
        frame = frame.loc[frame["entity"].isin(keep)].reset_index(drop=True)
        notes.append(
            f"Only the {MAX_ENTITIES} {entity} values with the most units were modelled; "
            f"{entity_count - MAX_ENTITIES} smaller ones were left out."
        )

    # Is there any price movement to learn from?
    by_entity_price = frame.groupby("entity")["price"]
    range_pct = 100.0 * (by_entity_price.max() - by_entity_price.min()) / by_entity_price.mean()
    if float(range_pct.max()) < MIN_PRICE_RANGE_PCT:
        raise insufficient_data(
            "Prices barely change in this data (less than "
            f"{MIN_PRICE_RANGE_PCT:.0f}% for every {entity or 'series'}), so the effect of "
            "price on demand cannot be estimated.",
            max_price_range_pct=round(float(range_pct.max()), 3),
        )

    frame["log_q"] = np.log(frame["quantity"])
    frame["log_p"] = np.log(frame["price"])
    n_entities = int(frame["entity"].nunique())

    x = frame[["log_p"]].copy()
    entity_dummies = pd.get_dummies(frame["entity"], prefix="entity", drop_first=True, dtype=float)
    period_dummies = pd.get_dummies(
        frame["bucket"].map(str), prefix="period", drop_first=True, dtype=float
    )
    if n_entities >= 2 and not _identified(frame["log_p"], entity_dummies, period_dummies):
        # Every entity changes price at the same times: period effects would soak up all of the
        # price variation and leave nothing to estimate from.
        x = pd.concat([x, entity_dummies, _time_controls(frame["bucket"])], axis=1)
        specification = (
            f"log(units) ~ log(price) + {entity} fixed effects + linear trend"
            + (" + month-of-year effects" if "month_2" in x.columns else "")
            + ", OLS with heteroskedasticity-robust (HC1) standard errors"
        )
        notes.append(
            f"Prices of all {entity} values move together over time, so {args.grain} effects "
            "cannot be separated from price. A trend term was used instead, which leaves the "
            "estimate more exposed to anything else that changed at the same time as prices."
        )
    elif n_entities >= 2:
        x = pd.concat(
            [
                x,
                entity_dummies,
                period_dummies,
            ],
            axis=1,
        )
        specification = (
            f"log(units) ~ log(price) + {entity} fixed effects + {args.grain} fixed effects, "
            "OLS with heteroskedasticity-robust (HC1) standard errors"
        )
    else:
        x = pd.concat([x, _time_controls(frame["bucket"])], axis=1)
        specification = (
            "log(units) ~ log(price) + linear trend"
            + (" + month-of-year effects" if x.shape[1] > 2 else "")
            + ", OLS with heteroskedasticity-robust (HC1) standard errors"
        )
        notes.append(
            "Only one series is available, so seasonality and trend are controlled with a simple "
            "trend term; the estimate is more exposed to confounding than a multi-product one."
        )
    if len(frame) - x.shape[1] - 1 < 10:
        raise insufficient_data(
            "There are too few observations relative to the number of products and periods "
            "to estimate elasticity.",
            observations=len(frame),
            parameters=x.shape[1] + 1,
        )

    model = _fit(frame["log_q"].to_numpy(), x)
    beta = float(model.params["log_p"])
    p_value = float(model.pvalues["log_p"])
    ci_low, ci_high = (float(v) for v in model.conf_int().loc["log_p"])

    interpretation: Literal[
        "elastic", "inelastic", "unit_elastic", "not_significant", "positive_unexpected"
    ]
    if p_value >= 0.05:
        interpretation = "not_significant"
    elif beta > 0:
        interpretation = "positive_unexpected"
    elif beta < -1.05:
        interpretation = "elastic"
    elif beta > -0.95:
        interpretation = "inelastic"
    else:
        interpretation = "unit_elastic"
    if interpretation == "positive_unexpected":
        notes.append(
            "Demand rose with price. This usually means something else drove both (for example "
            "prices raised during peak season), not that higher prices attract buyers."
        )

    per_entity: list[EntityElasticity] = []
    if n_entities >= 2 and args.top_n > 0:
        per_entity = _per_entity_estimates(
            frame,
            entity_dummies,
            period_dummies if "period_" in "".join(x.columns) else None,
            range_pct,
        )
        skipped = n_entities - len(per_entity)
        if skipped:
            notes.append(
                f"{skipped} {entity} value(s) had too few observations or price points for an "
                "individual estimate."
            )
        per_entity = per_entity[: args.top_n]

    return ElasticityOutput(
        price_column=price_name,
        quantity_column=quantity,
        entity_column=entity,
        grain=args.grain,
        specification=specification,
        elasticity=req(beta),
        std_error=req(model.bse["log_p"]),
        ci_low=req(ci_low),
        ci_high=req(ci_high),
        p_value=req(p_value, 6),
        r_squared=req(model.rsquared),
        n_obs=len(frame),
        n_entities=n_entities,
        price_variation_pct=req(float(range_pct.median()), 2),
        interpretation=interpretation,
        by_entity=per_entity,
        causal_warning=CAUSAL_WARNING,
        notes=notes,
    )
