"""Period labels: one parser, used by every tool and by the planner.

Pure calendar arithmetic with no dependency on the analytics engine, so that the
planner can resolve phrases such as 'last quarter' without importing analytics code.

2026              calendar year
2026-Q3           calendar quarter
2026-07           calendar month
2026-07-14        single day
2026-07-01..2026-08-15   inclusive custom range
"""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Literal

from decisense.contracts.tools import ResolvedPeriod


class InvalidPeriodError(ValueError):
    """A period label that does not follow the grammar above, or names an impossible date."""


PeriodKind = Literal["year", "quarter", "month", "day", "range"]

_YEAR = re.compile(r"^(\d{4})$")
_QUARTER = re.compile(r"^(\d{4})-?[Qq]([1-4])$")
_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_RANGE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$")


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise InvalidPeriodError(f"'{text}' is not a valid date.") from exc


def period_kind(label: str) -> PeriodKind:
    text = label.strip()
    if _YEAR.match(text):
        return "year"
    if _QUARTER.match(text):
        return "quarter"
    if _MONTH.match(text):
        return "month"
    if _DAY.match(text):
        return "day"
    if _RANGE.match(text):
        return "range"
    raise InvalidPeriodError(
        f"'{label}' is not a valid period. Use YYYY, YYYY-Qn, YYYY-MM, YYYY-MM-DD or "
        "YYYY-MM-DD..YYYY-MM-DD."
    )


def quarter_label(year: int, quarter: int) -> str:
    return f"{year}-Q{quarter}"


def month_label(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def parse_period(label: str) -> ResolvedPeriod:
    text = label.strip()
    kind = period_kind(text)
    if kind == "year":
        year = int(text)
        return ResolvedPeriod(label=text, start=date(year, 1, 1), end=date(year, 12, 31))
    if kind == "quarter":
        m = _QUARTER.match(text)
        assert m is not None
        year, quarter = int(m.group(1)), int(m.group(2))
        first_month = 3 * (quarter - 1) + 1
        last_month = first_month + 2
        return ResolvedPeriod(
            label=quarter_label(year, quarter),
            start=date(year, first_month, 1),
            end=date(year, last_month, calendar.monthrange(year, last_month)[1]),
        )
    if kind == "month":
        m = _MONTH.match(text)
        assert m is not None
        year, month = int(m.group(1)), int(m.group(2))
        if not 1 <= month <= 12:
            raise InvalidPeriodError(f"'{label}' is not a valid month.")
        return ResolvedPeriod(
            label=text,
            start=date(year, month, 1),
            end=date(year, month, calendar.monthrange(year, month)[1]),
        )
    if kind == "day":
        day = _date(text)
        return ResolvedPeriod(label=text, start=day, end=day)
    m = _RANGE.match(text)
    assert m is not None
    start, end = _date(m.group(1)), _date(m.group(2))
    if end < start:
        raise InvalidPeriodError(f"In '{label}' the end date is before the start date.")
    return ResolvedPeriod(label=text, start=start, end=end)


def previous_period(label: str) -> str:
    """The period of the same kind immediately before `label`."""
    kind = period_kind(label)
    period = parse_period(label)
    if kind == "year":
        return str(period.start.year - 1)
    if kind == "quarter":
        quarter = (period.start.month - 1) // 3 + 1
        year = period.start.year
        return quarter_label(year - 1, 4) if quarter == 1 else quarter_label(year, quarter - 1)
    if kind == "month":
        year, month = period.start.year, period.start.month
        return month_label(year - 1, 12) if month == 1 else month_label(year, month - 1)
    length = (period.end - period.start).days + 1
    prev_end = period.start - timedelta(days=1)
    prev_start = prev_end - timedelta(days=length - 1)
    if kind == "day":
        return prev_end.isoformat()
    return f"{prev_start.isoformat()}..{prev_end.isoformat()}"


def same_period_last_year(label: str) -> str:
    kind = period_kind(label)
    period = parse_period(label)
    if kind == "year":
        return str(period.start.year - 1)
    if kind == "quarter":
        return quarter_label(period.start.year - 1, (period.start.month - 1) // 3 + 1)
    if kind == "month":
        return month_label(period.start.year - 1, period.start.month)

    def shift(d: date) -> date:
        try:
            return d.replace(year=d.year - 1)
        except ValueError:  # 29 February
            return d.replace(year=d.year - 1, day=28)

    if kind == "day":
        return shift(period.start).isoformat()
    return f"{shift(period.start).isoformat()}..{shift(period.end).isoformat()}"


def quarter_of(day: date) -> str:
    return quarter_label(day.year, (day.month - 1) // 3 + 1)


def latest_complete_period(kind: Literal["quarter", "month", "year"], data_end: date) -> str:
    """Most recent period of `kind` that the data fully covers at its end."""
    if kind == "quarter":
        current = quarter_of(data_end)
    elif kind == "month":
        current = month_label(data_end.year, data_end.month)
    else:
        current = str(data_end.year)
    return current if parse_period(current).end <= data_end else previous_period(current)


def bucket_label(period_start: date, grain: str) -> str:
    """Human label for a time bucket that starts on `period_start`."""
    if grain == "year":
        return str(period_start.year)
    if grain == "quarter":
        return quarter_of(period_start)
    if grain == "month":
        return month_label(period_start.year, period_start.month)
    return period_start.isoformat()  # day, or the Monday that starts a week


def bucket_end(period_start: date, grain: str) -> date:
    """Last day (inclusive) of the bucket that starts on `period_start`."""
    if grain == "day":
        return period_start
    if grain == "week":
        return period_start + timedelta(days=6)
    if grain == "month":
        return parse_period(month_label(period_start.year, period_start.month)).end
    if grain == "quarter":
        return parse_period(quarter_of(period_start)).end
    return date(period_start.year, 12, 31)


def next_bucket(period_start: date, grain: str) -> date:
    return bucket_end(period_start, grain) + timedelta(days=1)
