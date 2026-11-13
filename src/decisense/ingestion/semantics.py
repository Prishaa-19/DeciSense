"""Column roles, business meaning, and the metric catalog.

All of this is deterministic and derived only from column names, types and
cardinalities. The metric catalog is the reason the system can refuse honestly:
a metric whose columns are absent is not in the catalog, so it cannot be
calculated, by a tool or by a model.
"""

from __future__ import annotations

import re

from decisense.common.sql import quote_ident as q
from decisense.contracts.dataset import (
    ColumnKind,
    ColumnProfile,
    ColumnRole,
    MetricDefinition,
    MetricKind,
    MetricUnit,
)

MAX_DIMENSION_CARDINALITY = 1000

_ID_NAME = re.compile(r"(^|_)(id|uuid|guid|key|code|number|no|num|zip|postal|postcode|phone|sku)$")
_TIME_PART_NAME = re.compile(
    r"^(year|month|quarter|week|day|weekday|day_of_week|hour|fiscal_year)$"
)
_FLAG_NAME = re.compile(r"(^is_|^has_|_flag$|^promotion$|^promo$|^on_promotion$|^returned$)")
_RATE_NAME = re.compile(
    r"(price|rate|score|rating|pct|percent|percentage|ratio|share|avg|average|age)"
)

# Business meaning -> candidate column names, most specific first.
SEMANTIC_NAMES: dict[str, list[str]] = {
    "revenue": [
        "revenue", "net_revenue", "total_revenue", "sales", "net_sales", "total_sales",
        "sales_amount", "revenue_amount", "amount", "total_amount", "gmv", "turnover",
        "order_value", "line_total", "total",
    ],
    "units": ["units", "units_sold", "quantity", "qty", "quantity_sold", "volume", "items", "item_count"],
    "price": ["price", "unit_price", "selling_price", "sale_price", "avg_price", "average_price", "list_price"],
    "cost": ["cost", "total_cost", "cogs", "cost_of_goods_sold", "unit_cost"],
    "profit": ["profit", "gross_profit", "net_profit"],
    "customer": ["customer_id", "customer", "client_id", "client", "user_id", "account_id", "customer_name"],
    "order": ["order_id", "transaction_id", "invoice_id", "invoice_no", "invoice_number", "order_number", "invoice"],
    "product": ["product_name", "product", "item_name", "item", "sku", "product_id", "product_code"],
    "category": ["category", "product_category", "department", "segment"],
    "region": ["region", "territory", "market", "country", "state", "city", "geo", "area"],
    "channel": ["channel", "sales_channel", "source", "platform"],
    "promotion": ["promotion", "promo", "on_promotion", "is_promo", "discount_flag"],
}  # fmt: skip
_NUMERIC_MEANINGS = {"revenue", "units", "price", "cost", "profit"}
_KEYWORDS: dict[str, list[str]] = {
    "revenue": ["revenue", "sales"],
    "units": ["units", "quantity", "qty"],
    "price": ["price"],
    "cost": ["cost", "cogs"],
    "profit": ["profit"],
    "customer": ["customer", "client"],
    "product": ["product", "sku"],
}


def infer_role(
    *,
    name: str,
    kind: ColumnKind,
    unique_count: int,
    non_null_count: int,
    is_integer: bool,
    is_binary: bool = False,
) -> ColumnRole:
    if kind is ColumnKind.DATETIME:
        return ColumnRole.DATE
    if kind is ColumnKind.BOOLEAN:
        return ColumnRole.DIMENSION
    unique_ratio = unique_count / non_null_count if non_null_count else 0.0
    looks_like_id = bool(_ID_NAME.search(name))

    if kind is ColumnKind.NUMERIC:
        if looks_like_id:
            return ColumnRole.IDENTIFIER
        if _TIME_PART_NAME.match(name) or _FLAG_NAME.search(name):
            return ColumnRole.DIMENSION
        if is_binary:
            return ColumnRole.DIMENSION  # flag stored as 0/1
        if is_integer and non_null_count > 50 and unique_ratio > 0.98:
            return ColumnRole.IDENTIFIER  # row counter / surrogate key
        return ColumnRole.MEASURE

    # text
    if looks_like_id:
        return ColumnRole.IDENTIFIER
    if non_null_count > 50 and unique_ratio > 0.9:
        return ColumnRole.IDENTIFIER if unique_count == non_null_count else ColumnRole.OTHER
    if unique_count <= MAX_DIMENSION_CARDINALITY:
        return ColumnRole.DIMENSION
    return ColumnRole.OTHER


def infer_semantics(columns: list[ColumnProfile]) -> dict[str, str]:
    """Map business meanings to columns. Exact names win, then keyword matches."""
    by_name = {c.name: c for c in columns}
    semantic: dict[str, str] = {}
    taken: set[str] = set()

    def acceptable(meaning: str, col: ColumnProfile) -> bool:
        if col.name in taken:
            return False
        if meaning in _NUMERIC_MEANINGS:
            return col.kind is ColumnKind.NUMERIC and col.role is ColumnRole.MEASURE
        if meaning in ("customer", "order"):
            return col.role in (ColumnRole.IDENTIFIER, ColumnRole.DIMENSION, ColumnRole.OTHER)
        if meaning == "product":
            return col.role in (ColumnRole.DIMENSION, ColumnRole.IDENTIFIER)
        return col.role is ColumnRole.DIMENSION

    for meaning, names in SEMANTIC_NAMES.items():
        for candidate in names:
            col = by_name.get(candidate)
            if col is not None and acceptable(meaning, col):
                semantic[meaning] = col.name
                taken.add(col.name)
                break
    for meaning, keywords in _KEYWORDS.items():
        if meaning in semantic:
            continue
        matches = [
            c
            for c in columns
            if acceptable(meaning, c) and any(k in c.name.split("_") for k in keywords)
        ]
        if matches:
            best = min(matches, key=lambda c: (len(c.name), c.name))
            semantic[meaning] = best.name
            taken.add(best.name)
    return semantic


def build_metric_catalog(
    columns: list[ColumnProfile], semantic: dict[str, str]
) -> list[MetricDefinition]:
    metrics: list[MetricDefinition] = []
    used: set[str] = set()

    revenue = semantic.get("revenue")
    units = semantic.get("units")
    price = semantic.get("price")
    cost = semantic.get("cost")
    profit = semantic.get("profit")
    customer = semantic.get("customer")
    order = semantic.get("order")

    revenue_sql: str | None = None
    revenue_cols: list[str] = []
    if revenue:
        revenue_sql, revenue_cols = f"SUM({q(revenue)})", [revenue]
        revenue_desc = f"Sum of '{revenue}'."
    elif price and units:
        revenue_sql, revenue_cols = f"SUM({q(price)} * {q(units)})", [price, units]
        revenue_desc = f"No revenue column exists; computed as '{price}' x '{units}' per row."
    if revenue_sql:
        metrics.append(
            MetricDefinition(
                name="revenue", label="Revenue", kind=MetricKind.SUM, expression=revenue_sql,
                columns=revenue_cols, unit=MetricUnit.CURRENCY, additive=True,
                description=revenue_desc, aliases=["sales", "turnover", "income", "top line"],
            )
        )  # fmt: skip
        used.update(revenue_cols)

    if units:
        metrics.append(
            MetricDefinition(
                name="units", label="Units sold", kind=MetricKind.SUM, expression=f"SUM({q(units)})",
                columns=[units], unit=MetricUnit.COUNT, additive=True,
                description=f"Sum of '{units}'.",
                aliases=["quantity", "volume", "units sold", "demand", "items sold"],
            )
        )  # fmt: skip
        used.add(units)

    cost_sql: str | None = None
    cost_cols: list[str] = []
    if cost:
        if "unit" in cost.split("_") and units:
            cost_sql, cost_cols = f"SUM({q(cost)} * {q(units)})", [cost, units]
            cost_desc = f"'{cost}' is treated as a per-unit cost and multiplied by '{units}'."
        else:
            cost_sql, cost_cols = f"SUM({q(cost)})", [cost]
            cost_desc = f"Sum of '{cost}', treated as the total cost of each row."
        metrics.append(
            MetricDefinition(
                name="cost", label="Cost", kind=MetricKind.SUM, expression=cost_sql,
                columns=cost_cols, unit=MetricUnit.CURRENCY, additive=True, higher_is_better=False,
                description=cost_desc, aliases=["costs", "cogs", "cost of goods"],
            )
        )  # fmt: skip
        used.update(cost_cols)

    profit_sql: str | None = None
    if profit:
        profit_sql = f"SUM({q(profit)})"
        profit_cols = [profit]
        profit_desc = f"Sum of '{profit}'."
        used.add(profit)
    elif revenue_sql and cost_sql:
        profit_sql = f"({revenue_sql} - {cost_sql})"
        profit_cols = sorted({*revenue_cols, *cost_cols})
        profit_desc = "Revenue minus cost. Covers only the costs present in the dataset."
    if profit_sql:
        metrics.append(
            MetricDefinition(
                name="gross_profit", label="Gross profit", kind=MetricKind.DIFFERENCE,
                expression=profit_sql, columns=profit_cols, unit=MetricUnit.CURRENCY, additive=True,
                description=profit_desc, aliases=["profit", "profits", "earnings", "gross profit"],
            )
        )  # fmt: skip
        if revenue_sql:
            metrics.append(
                MetricDefinition(
                    name="gross_margin", label="Gross margin %", kind=MetricKind.MARGIN,
                    expression=f"100.0 * {profit_sql} / NULLIF({revenue_sql}, 0)",
                    columns=sorted({*profit_cols, *revenue_cols}), unit=MetricUnit.PERCENT,
                    additive=False, description="Gross profit as a percentage of revenue.",
                    aliases=["margin", "margins", "profit margin", "profitability"],
                )
            )  # fmt: skip

    if revenue_sql and units:
        metrics.append(
            MetricDefinition(
                name="average_price", label="Average selling price", kind=MetricKind.RATIO,
                expression=f"{revenue_sql} / NULLIF(SUM({q(units)}), 0)",
                columns=sorted({*revenue_cols, units}), unit=MetricUnit.CURRENCY, additive=False,
                description="Revenue divided by units (unit-weighted average price).",
                aliases=["price", "prices", "average price", "asp", "selling price"],
            )
        )  # fmt: skip
    elif price:
        metrics.append(
            MetricDefinition(
                name="average_price", label="Average price", kind=MetricKind.MEAN,
                expression=f"AVG({q(price)})", columns=[price], unit=MetricUnit.CURRENCY,
                additive=False, description=f"Unweighted mean of '{price}'.",
                aliases=["price", "prices", "average price"],
            )
        )  # fmt: skip
    if price:
        used.add(price)

    if customer:
        metrics.append(
            MetricDefinition(
                name="customer_count", label="Active customers", kind=MetricKind.COUNT_DISTINCT,
                expression=f"COUNT(DISTINCT {q(customer)})", columns=[customer],
                unit=MetricUnit.COUNT, additive=False,
                description=f"Distinct values of '{customer}'.",
                aliases=["customers", "number of customers", "active customers", "buyers", "clients"],
            )
        )  # fmt: skip
        if revenue_sql:
            metrics.append(
                MetricDefinition(
                    name="revenue_per_customer", label="Revenue per customer", kind=MetricKind.RATIO,
                    expression=f"{revenue_sql} / NULLIF(COUNT(DISTINCT {q(customer)}), 0)",
                    columns=sorted({*revenue_cols, customer}), unit=MetricUnit.CURRENCY,
                    additive=False, description="Revenue divided by distinct customers.",
                    aliases=["revenue per customer", "customer value", "spend per customer", "arpu"],
                )
            )  # fmt: skip

    if order:
        metrics.append(
            MetricDefinition(
                name="order_count", label="Orders", kind=MetricKind.COUNT_DISTINCT,
                expression=f"COUNT(DISTINCT {q(order)})", columns=[order], unit=MetricUnit.COUNT,
                additive=False, description=f"Distinct values of '{order}'.",
                aliases=["orders", "number of orders", "transactions", "purchases"],
            )
        )  # fmt: skip
        if revenue_sql:
            metrics.append(
                MetricDefinition(
                    name="average_order_value", label="Average order value", kind=MetricKind.RATIO,
                    expression=f"{revenue_sql} / NULLIF(COUNT(DISTINCT {q(order)}), 0)",
                    columns=sorted({*revenue_cols, order}), unit=MetricUnit.CURRENCY, additive=False,
                    description="Revenue divided by distinct orders.",
                    aliases=["aov", "average order value", "basket size", "order value"],
                )
            )  # fmt: skip

    metrics.append(
        MetricDefinition(
            name="row_count", label="Rows", kind=MetricKind.COUNT_ROWS, expression="COUNT(*)",
            columns=[], unit=MetricUnit.COUNT, additive=True,
            description="Number of rows (records) in the dataset.",
            aliases=["rows", "records", "line items", "entries"],
        )
    )  # fmt: skip

    # Any remaining measure gets a generic metric so nothing numeric is unreachable.
    names = {m.name for m in metrics}
    for col in columns:
        if col.role is not ColumnRole.MEASURE or col.name in used:
            continue
        is_rate = bool(_RATE_NAME.search(col.name))
        name = f"average_{col.name}" if is_rate else f"total_{col.name}"
        if name in names:
            continue
        label = col.name.replace("_", " ")
        metrics.append(
            MetricDefinition(
                name=name,
                label=("Average " if is_rate else "Total ") + label,
                kind=MetricKind.MEAN if is_rate else MetricKind.SUM,
                expression=f"AVG({q(col.name)})" if is_rate else f"SUM({q(col.name)})",
                columns=[col.name],
                unit=MetricUnit.NUMBER,
                additive=not is_rate,
                description=("Mean" if is_rate else "Sum") + f" of '{col.name}'.",
                aliases=[label, col.name],
            )
        )
        names.add(name)
    return metrics
