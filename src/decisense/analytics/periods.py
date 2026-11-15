"""Period helpers for analytics code.

The implementation lives in `decisense.common.periods`. This module re-exports it and turns
`InvalidPeriodError` into an `AnalyticsError` with code `invalid_input`, so that every failure
leaving the analytics layer carries a tool error code.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

from decisense.analytics.errors import invalid_input
from decisense.common import periods as _periods
from decisense.common.periods import (
    PeriodKind,
    bucket_end,
    bucket_label,
    month_label,
    next_bucket,
    quarter_label,
    quarter_of,
)

P = ParamSpec("P")
R = TypeVar("R")


def _translated(function: Callable[P, R]) -> Callable[P, R]:
    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except _periods.InvalidPeriodError as exc:
            raise invalid_input(str(exc)) from exc

    return wrapper


period_kind = _translated(_periods.period_kind)
parse_period = _translated(_periods.parse_period)
previous_period = _translated(_periods.previous_period)
same_period_last_year = _translated(_periods.same_period_last_year)
latest_complete_period = _translated(_periods.latest_complete_period)

__all__ = [
    "PeriodKind",
    "bucket_end",
    "bucket_label",
    "latest_complete_period",
    "month_label",
    "next_bucket",
    "parse_period",
    "period_kind",
    "previous_period",
    "quarter_label",
    "quarter_of",
    "same_period_last_year",
]
