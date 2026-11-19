"""Number and period formatting for statements shown to the user.

Formatting is deliberately lossy in a controlled way: the grounding check
(`grounding.py`) knows that "482.9K" claims a value within 50 of 482,900 and
verifies exactly that. No currency symbol is added, because the system does not
know which currency an uploaded file uses.
"""

from __future__ import annotations

import calendar
import re
from typing import Any

_QUARTER = re.compile(r"^(\d{4})-Q([1-4])$")
_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
_RANGE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$")

GRAIN_ADJECTIVE = {
    "day": "daily",
    "week": "weekly",
    "month": "monthly",
    "quarter": "quarterly",
    "year": "yearly",
}


def compact(value: float) -> str:
    """482857.43 -> '482.9K'; 1234567 -> '1.23M'; 950.25 -> '950'; 12.5 -> '12.50'."""
    magnitude = abs(value)
    if magnitude >= 1e9:
        return f"{value / 1e9:.2f}B"
    if magnitude >= 1e6:
        return f"{value / 1e6:.2f}M"
    if magnitude >= 1e4:
        return f"{value / 1e3:.1f}K"
    if magnitude >= 100:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def value_text(value: float | None, unit: str = "number") -> str:
    if value is None:
        return "not available"
    if unit == "percent":
        return f"{value:.1f}%"
    if unit == "count":
        return f"{value:,.0f}"
    return compact(value)


def signed(value: float, unit: str = "number") -> str:
    """Value with an explicit sign: '+12.3K', '-59.2K', '+5.0 percentage points'."""
    sign = "+" if value > 0 else "-" if value < 0 else ""
    if unit == "percent":
        return f"{sign}{abs(value):.1f} percentage points"
    return f"{sign}{value_text(abs(value), unit)}"


def pct(value: float, *, with_sign: bool = False) -> str:
    return f"{value:+.1f}%" if with_sign else f"{value:.1f}%"


def share_pct(share: float) -> str:
    """A 0..1 share as a percentage: 0.5831 -> '58.3%'."""
    return f"{100.0 * share:.1f}%"


def p_value_text(p: float | None) -> str:
    if p is None:
        return "p not available"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def coefficient(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 100:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    return f"{value:.4f}"


def period_text(label: str) -> str:
    """'2026-Q3' -> 'Q3 2026'; '2026-07' -> 'July 2026'; ranges and days stay ISO."""
    quarter = _QUARTER.match(label)
    if quarter:
        return f"Q{quarter.group(2)} {quarter.group(1)}"
    month = _MONTH.match(label)
    if month and 1 <= int(month.group(2)) <= 12:
        return f"{calendar.month_name[int(month.group(2))]} {month.group(1)}"
    span = _RANGE.match(label)
    if span:
        return f"{span.group(1)} to {span.group(2)}"
    return label


def column_text(name: str) -> str:
    """'product_name' -> 'product name'."""
    return name.replace("_", " ")


def count_noun(count: int, noun: str) -> str:
    """'3 months', '1 month'."""
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


_FLAG_VALUES = {"0", "1", "true", "false", "yes", "no"}


def member_text(dimension: str, member: str) -> str:
    """A dimension value as a reader can understand it: '0' of 'promotion' -> 'promotion = 0'."""
    if member.strip().lower() in _FLAG_VALUES:
        return f"{column_text(dimension)} = {member}"
    return member


def join_names(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def filters_text(filters: list[dict[str, Any]] | None) -> str:
    """Human description of tool filters, e.g. ' for category = Electronics'."""
    if not filters:
        return ""
    words = {
        "eq": "=", "ne": "is not", "in": "in", "not_in": "not in",
        "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
    }  # fmt: skip
    parts = []
    for f in filters:
        value = f.get("value")
        shown = ", ".join(str(v) for v in value) if isinstance(value, list) else str(value)
        parts.append(
            f"{column_text(str(f.get('column')))} {words.get(str(f.get('op', 'eq')), '=')} {shown}"
        )
    return " for " + " and ".join(parts)
