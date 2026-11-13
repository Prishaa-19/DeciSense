from __future__ import annotations

from pathlib import Path

import pytest

from decisense.common.config import Settings
from decisense.common.ids import new_id
from decisense.storage.object_store import InvalidObjectKeyError, LocalObjectStore


def test_ids_are_prefixed_and_unique() -> None:
    ids = {new_id("ds") for _ in range(500)}
    assert len(ids) == 500
    assert all(i.startswith("ds_") for i in ids)


def test_settings_never_expose_secrets() -> None:
    s = Settings(_env_file=None, llm_api_key="sk-very-secret", api_key="hunter2")  # type: ignore[call-arg]
    assert "sk-very-secret" not in repr(s)
    assert "hunter2" not in repr(s)
    assert "sk-very-secret" not in s.model_dump_json()
    assert s.llm_api_key.get_secret_value() == "sk-very-secret"


def test_empty_provider_env_value_means_none() -> None:
    s = Settings(_env_file=None, llm_provider="", llm_fallback_provider="")  # type: ignore[call-arg]
    assert s.llm_provider == "none"
    assert s.llm_fallback_provider == "none"


def test_object_store_round_trip_and_delete(tmp_path: Path) -> None:
    store = LocalObjectStore(tmp_path / "objects")
    store.put("datasets/ds_1/raw.csv", b"a,b\n1,2\n")
    assert store.exists("datasets/ds_1/raw.csv")
    assert store.get("datasets/ds_1/raw.csv") == b"a,b\n1,2\n"
    assert store.local_path("datasets/ds_1/raw.csv").is_file()
    store.delete_prefix("datasets/ds_1")
    assert not store.exists("datasets/ds_1/raw.csv")


@pytest.mark.parametrize(
    "key", ["../escape.txt", "/abs/path", "a/../../b", "C:\\windows\\x", "a\\b", ""]
)
def test_object_store_rejects_keys_that_escape_the_root(tmp_path: Path, key: str) -> None:
    store = LocalObjectStore(tmp_path / "objects")
    with pytest.raises(InvalidObjectKeyError):
        store.put(key, b"x")
