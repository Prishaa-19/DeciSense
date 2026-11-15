from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from decisense.api.context import AppContext, build_context
from decisense.common.config import Settings
from decisense.common.logging import configure_logging


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "app_env": "test",
        "database_url": f"sqlite:///{(tmp_path / 'meta.db').as_posix()}",
        "storage_root": tmp_path / "objects",
        "llm_provider": "none",
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture(autouse=True, scope="session")
def _quiet_logs() -> None:
    configure_logging("WARNING")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def ctx(settings: Settings) -> Iterator[AppContext]:
    context = build_context(settings)
    yield context
    context.close()
