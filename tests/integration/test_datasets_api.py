"""Upload -> store -> DuckDB, through the HTTP API."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from decisense.api.context import AppContext, build_context
from decisense.api.main import create_app
from decisense.storage.warehouse import QueryTimeoutError, open_dataset
from tests.conftest import make_settings

CSV = (
    "date,product,region,units,price,revenue\n"
    "2026-01-01,Widget,North,2,10.0,20.0\n"
    "2026-01-02,Widget,South,1,10.0,10.0\n"
    "2026-02-03,Gadget,North,3,20.0,60.0\n"
)


@pytest.fixture
def client(ctx: AppContext) -> TestClient:
    return TestClient(create_app(context=ctx))


def _upload(client: TestClient, content: bytes = CSV.encode(), filename: str = "sales.csv"):  # type: ignore[no-untyped-def]
    return client.post("/api/v1/datasets", files={"file": (filename, content, "text/csv")})


def test_upload_csv_returns_profile_and_is_listed(client: TestClient) -> None:
    response = _upload(client)
    assert response.status_code == 201, response.text
    dataset = response.json()["dataset"]
    assert dataset["id"].startswith("ds_")
    assert dataset["file_type"] == "csv"
    assert dataset["profile"]["row_count"] == 3
    assert dataset["profile"]["primary_date_column"] == "date"
    assert len(dataset["content_hash"]) == 64

    listed = client.get("/api/v1/datasets").json()["datasets"]
    assert [d["id"] for d in listed] == [dataset["id"]]
    fetched = client.get(f"/api/v1/datasets/{dataset['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["dataset"]["profile"]["column_count"] == 6


def test_upload_xlsx(client: TestClient) -> None:
    buffer = io.BytesIO()
    pd.read_csv(io.StringIO(CSV)).to_excel(buffer, index=False, engine="openpyxl")
    response = _upload(client, buffer.getvalue(), "sales.xlsx")
    assert response.status_code == 201, response.text
    profile = response.json()["dataset"]["profile"]
    assert profile["row_count"] == 3
    assert {m["name"] for m in profile["metrics"]} >= {"revenue", "units", "average_price"}


def test_uploading_identical_bytes_returns_the_same_dataset(client: TestClient) -> None:
    first = _upload(client).json()["dataset"]["id"]
    second = _upload(client, filename="renamed.csv").json()["dataset"]["id"]
    assert first == second
    assert len(client.get("/api/v1/datasets").json()["datasets"]) == 1


@pytest.mark.parametrize(
    ("filename", "content", "status", "code"),
    [
        ("notes.txt", b"hello", 422, "upload_rejected"),
        ("empty.csv", b"", 422, "upload_rejected"),
        ("ragged.csv", b"a,b\n1,2\n3,4,5,6\n", 422, "upload_rejected"),
        ("fake.xlsx", b"not a workbook", 422, "upload_rejected"),
    ],
)
def test_bad_uploads_are_rejected_with_a_clear_error(
    client: TestClient, filename: str, content: bytes, status: int, code: str
) -> None:
    response = _upload(client, content, filename)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert client.get("/api/v1/datasets").json()["datasets"] == []


def test_oversized_upload_is_rejected(tmp_path: Path) -> None:
    context = build_context(make_settings(tmp_path, max_upload_mb=1))
    client = TestClient(create_app(context=context))
    big = b"a,b\n" + b"1,2\n" * 400_000  # ~1.6 MB
    response = _upload(client, big)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "upload_too_large"
    context.close()


def test_hostile_filename_never_reaches_the_filesystem(client: TestClient, ctx: AppContext) -> None:
    response = _upload(client, filename="../../../evil.csv")
    assert response.status_code == 201
    dataset = response.json()["dataset"]
    assert dataset["filename"] == "evil.csv"
    root = ctx.settings.storage_root.resolve()
    stored = ctx.datasets.get(dataset["id"])
    assert stored is not None
    assert ctx.store.local_path(stored.table_key).is_relative_to(root)
    assert not (root.parent / "evil.csv").exists()


def test_datasets_are_isolated_by_owner(tmp_path: Path) -> None:
    context = build_context(make_settings(tmp_path))
    meta = context.ingestion.ingest(filename="a.csv", data=CSV.encode(), owner="alice")
    assert context.datasets.get(meta.id, "alice") is not None
    assert context.datasets.get(meta.id, "bob") is None
    assert context.datasets.list("bob") == []
    assert context.ingestion.delete(meta.id, "bob") is False
    assert context.datasets.get(meta.id, "alice") is not None
    context.close()


def test_delete_removes_metadata_and_files(client: TestClient, ctx: AppContext) -> None:
    dataset_id = _upload(client).json()["dataset"]["id"]
    stored = ctx.datasets.get(dataset_id)
    assert stored is not None
    assert ctx.store.exists(stored.table_key)
    assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 204
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 404
    assert not ctx.store.exists(stored.table_key)
    assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 404


def test_stored_table_is_queryable_in_a_sandboxed_duckdb(
    client: TestClient, ctx: AppContext
) -> None:
    dataset_id = _upload(client).json()["dataset"]["id"]
    stored = ctx.datasets.get(dataset_id)
    assert stored is not None
    path = ctx.store.local_path(stored.table_key)

    with open_dataset(path) as con:
        assert con.fetchone('SELECT SUM("revenue"), COUNT(*) FROM dataset') == (90.0, 3)
        types = {r[0]: r[1] for r in con.fetchall("DESCRIBE dataset")}
        assert types["date"].startswith("TIMESTAMP")
        assert types["units"] == "BIGINT"
        assert con.queries[0].startswith("SELECT SUM")
        # The sandbox: no file access, no config changes, even with valid SQL.
        for forbidden in (
            f"SELECT * FROM read_parquet('{path.as_posix()}')",
            "COPY dataset TO 'leak.csv'",
            "SET enable_external_access = true",
            "ATTACH 'other.db'",
        ):
            with pytest.raises(Exception, match=r"(?i)permission|cannot|disabled|locked"):
                con.fetchall(forbidden)


def test_long_running_query_is_interrupted(client: TestClient, ctx: AppContext) -> None:
    dataset_id = _upload(client).json()["dataset"]["id"]
    stored = ctx.datasets.get(dataset_id)
    assert stored is not None
    with (
        open_dataset(ctx.store.local_path(stored.table_key), timeout_seconds=0.3) as con,
        pytest.raises(QueryTimeoutError),
    ):
        con.fetchall("SELECT COUNT(*) FROM range(100000000000) a, range(1000) b")


def test_sample_dataset_loads_and_is_marked_synthetic(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    context = build_context(make_settings(tmp_path, sample_data_dir=repo_root / "data" / "sample"))
    client = TestClient(create_app(context=context))
    response = client.post("/api/v1/datasets/sample", json={"name": "retail"})
    assert response.status_code == 201, response.text
    dataset = response.json()["dataset"]
    assert dataset["is_synthetic"] is True
    assert dataset["profile"]["row_count"] > 40_000
    assert dataset["profile"]["semantic"]["product"] == "product_name"
    assert client.post("/api/v1/datasets/sample", json={"name": "nope"}).status_code == 400
    context.close()
