"""Time helpers. All timestamps are timezone-aware UTC."""

from __future__ import annotations

from datetime import UTC, datetime


def utcnow() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime) -> datetime:
    """SQLite drops tzinfo on round-trip; restore it."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
