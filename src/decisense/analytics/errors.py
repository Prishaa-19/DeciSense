"""Errors raised by analytics functions. Each carries a stable tool error code."""

from __future__ import annotations

from typing import Any

from decisense.contracts.tools import ToolErrorCode


class AnalyticsError(Exception):
    def __init__(
        self, code: ToolErrorCode, message: str, *, details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


def invalid_input(message: str, **details: Any) -> AnalyticsError:
    return AnalyticsError(ToolErrorCode.INVALID_INPUT, message, details=details)


def missing_column(column: str, available: list[str]) -> AnalyticsError:
    return AnalyticsError(
        ToolErrorCode.MISSING_COLUMN,
        f"The dataset has no column named '{column}'.",
        details={"column": column, "available_columns": available},
    )


def metric_unavailable(metric: str, available: list[str]) -> AnalyticsError:
    return AnalyticsError(
        ToolErrorCode.METRIC_UNAVAILABLE,
        f"The dataset does not contain the columns needed to calculate '{metric}'.",
        details={"metric": metric, "available_metrics": available},
    )


def insufficient_data(message: str, **details: Any) -> AnalyticsError:
    return AnalyticsError(ToolErrorCode.INSUFFICIENT_DATA, message, details=details)
