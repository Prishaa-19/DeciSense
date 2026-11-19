from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from decisense.api.context import AppContext, build_context
from decisense.common.config import Settings
from decisense.common.logging import configure_logging
from tests.helpers import PipelineEnv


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


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def retail_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[PipelineEnv]:
    """The bundled synthetic retail dataset, ingested once for the whole test session."""
    from tests.helpers import make_env

    csv = (REPO_ROOT / "data" / "sample" / "retail_synthetic.csv").read_bytes()
    env = make_env(tmp_path_factory.mktemp("retail_env"), csv, "Retail (synthetic)")
    yield env
    env.ctx.close()


@pytest.fixture(scope="session")
def minimal_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[PipelineEnv]:
    """A small table with no cost, price, units or customer columns."""
    from tests.helpers import make_env

    csv = (REPO_ROOT / "data" / "fixtures" / "store_sales_minimal.csv").read_bytes()
    env = make_env(tmp_path_factory.mktemp("minimal_env"), csv, "Store sales")
    yield env
    env.ctx.close()
