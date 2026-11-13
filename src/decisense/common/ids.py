"""Prefixed random identifiers (ds_, se_, an_, ev_, ...)."""

from __future__ import annotations

import uuid


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"
