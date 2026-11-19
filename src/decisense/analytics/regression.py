"""Ordinary least squares regression of a numeric target on chosen features."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

from decisense.analytics.context import AnalysisContext, num, req
from decisense.analytics.errors import insufficient_data, invalid_input
from decisense.common.sql import quote_ident as q
from decisense.contracts.dataset import ColumnKind
from decisense.contracts.tools import Coefficient, RegressionInput, RegressionOutput

MAX_CATEGORY_LEVELS = 12
MAX_ROWS = 200_000
_AVERAGED = re.compile(r"(price|rate|score|rating|pct|percent|ratio|share|avg|average)")
CAUSAL_WARNING = (
    "Regression coefficients describe associations in historical data. They are not causal "
    "effects: variables that are not in the model can drive both a feature and the target."
)


def run_regression(ctx: AnalysisContext, args: RegressionInput) -> RegressionOutput:
    ctx.numeric_column(args.target)
    if args.target in args.features:
        raise invalid_input("The target cannot also be a feature.")
    if len(set(args.features)) != len(args.features):
        raise invalid_input("Features must be distinct.")
    kinds = {name: ctx.column(name).kind for name in args.features}
    notes: list[str] = []
    where, params = ctx.where(None, args.filters)

    if args.grain == "row":
        columns = ", ".join(q(c) for c in [args.target, *args.features])
        rows = ctx.con.fetchall(
            f"SELECT {columns} FROM dataset{where} ORDER BY ALL LIMIT {MAX_ROWS + 1}", params
        )
        if len(rows) > MAX_ROWS:
            raise invalid_input(
                f"More than {MAX_ROWS:,} rows match; aggregate with grain='day', 'week' or 'month'."
            )
        frame = pd.DataFrame(rows, columns=[args.target, *args.features])
    else:
        non_numeric = [f for f, k in kinds.items() if k is not ColumnKind.NUMERIC]
        if non_numeric:
            raise invalid_input(
                "Categorical features cannot be aggregated over time; use grain='row'.",
                features=non_numeric,
            )

        def aggregate(column: str) -> str:
            function = "AVG" if _AVERAGED.search(column) else "SUM"
            return f"{function}({q(column)}) AS {q(column)}"

        select = ", ".join(aggregate(c) for c in [args.target, *args.features])
        rows = ctx.con.fetchall(
            f"SELECT CAST(date_trunc('{args.grain}', {ctx.date_expr()}) AS DATE) AS bucket, {select} "
            f"FROM dataset{where} GROUP BY 1 ORDER BY 1",
            params,
        )
        frame = pd.DataFrame(rows, columns=["bucket", args.target, *args.features]).drop(
            columns=["bucket"]
        )
        averaged = [c for c in [args.target, *args.features] if _AVERAGED.search(c)]
        notes.append(
            f"Values are aggregated per {args.grain}: summed"
            + (f", except {', '.join(averaged)} which are averaged." if averaged else ".")
        )

    before = len(frame)
    frame = frame.dropna()
    if before - len(frame):
        notes.append(f"{before - len(frame):,} row(s) with missing values were left out.")

    y = pd.to_numeric(frame[args.target], errors="coerce").astype(float)
    parts: list[pd.DataFrame] = []
    for feature in args.features:
        if kinds[feature] is ColumnKind.NUMERIC:
            parts.append(
                pd.to_numeric(frame[feature], errors="coerce").astype(float).to_frame(feature)
            )
            continue
        levels = frame[feature].astype(str)
        if levels.nunique() > MAX_CATEGORY_LEVELS:
            raise invalid_input(
                f"'{feature}' has {levels.nunique()} categories; at most {MAX_CATEGORY_LEVELS} "
                "are supported as a regression feature."
            )
        dummies = pd.get_dummies(
            levels, prefix=feature, prefix_sep="=", drop_first=True, dtype=float
        )
        baseline = sorted(levels.unique())[0]
        notes.append(f"'{feature}' is compared against the baseline category '{baseline}'.")
        parts.append(dummies)
    x = pd.concat(parts, axis=1)
    x = x.loc[:, x.nunique() > 1]
    if x.shape[1] == 0:
        raise insufficient_data("None of the features vary in the selected data.")

    minimum = max(20, 5 * x.shape[1])
    if len(frame) < minimum:
        raise insufficient_data(
            f"The regression needs at least {minimum} observations for {x.shape[1]} term(s); "
            f"{len(frame)} are available.",
            observations=len(frame),
        )
    if float(y.std()) == 0.0:
        raise insufficient_data(f"'{args.target}' does not vary in the selected data.")

    design = sm.add_constant(x, has_constant="add")
    if np.linalg.matrix_rank(design.to_numpy()) < design.shape[1]:
        raise invalid_input(
            "Some features are perfectly collinear (one is an exact combination of others). "
            "Remove one of them."
        )
    model = sm.OLS(y.to_numpy(), design).fit(cov_type="HC1")
    intervals = model.conf_int()
    coefficients = [
        Coefficient(
            term="intercept" if term == "const" else str(term),
            estimate=req(model.params[term], 6),
            std_error=req(model.bse[term], 6),
            t_value=req(model.tvalues[term], 4),
            p_value=req(model.pvalues[term], 6),
            ci_low=req(intervals.loc[term, 0], 6),
            ci_high=req(intervals.loc[term, 1], 6),
            significant=bool(model.pvalues[term] < 0.05),
        )
        for term in design.columns
    ]
    return RegressionOutput(
        target=args.target,
        features=args.features,
        grain=args.grain,
        n_obs=len(frame),
        r_squared=req(model.rsquared, 6),
        adj_r_squared=req(model.rsquared_adj, 6),
        f_p_value=num(model.f_pvalue, 6),
        coefficients=coefficients,
        causal_warning=CAUSAL_WARNING,
        notes=notes,
    )
