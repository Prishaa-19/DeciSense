"""Per-visitor workspaces and rate limits, as used by the public demo."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from decisense.api.context import build_context
from decisense.api.deps import Principal
from decisense.api.main import API_PREFIX, create_app
from decisense.api.ratelimit import RateLimiter
from decisense.common.errors import RateLimitedError
from tests.conftest import make_settings

KEY = "s3cret"
CSV = (
    b"date,product,region,units,price,revenue\n"
    b"2026-01-01,Widget,North,2,10.0,20.0\n"
    b"2026-01-02,Widget,South,1,10.0,10.0\n"
    b"2026-02-03,Gadget,North,3,20.0,60.0\n"
)

MakeClient = Callable[..., TestClient]


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[MakeClient]:
    contexts = []

    def make(**settings: Any) -> TestClient:
        root = tmp_path / str(len(contexts))
        root.mkdir()
        context = build_context(make_settings(root, **settings))
        contexts.append(context)
        app = create_app(context=context)

        @app.get(f"{API_PREFIX}/whoami")
        def whoami(principal: Principal) -> dict[str, str]:
            return {"principal": principal}

        return TestClient(app)

    yield make
    for context in contexts:
        context.close()


def as_visitor(visitor: str, ip: str | None = None) -> dict[str, str]:
    headers = {"x-api-key": KEY, "x-decisense-visitor": visitor}
    return headers | ({"x-decisense-client-ip": ip} if ip else {})


def upload(client: TestClient, headers: dict[str, str]) -> Any:
    return client.post(
        "/api/v1/datasets", files={"file": ("sales.csv", CSV, "text/csv")}, headers=headers
    )


def test_the_visitor_is_named_only_by_a_caller_holding_the_api_key(make_client: MakeClient) -> None:
    keyed = make_client(api_key=KEY)
    visitor = "0b6e1c2a-4f7d-4a51-9c3e-8d2f6a1b7e90"
    assert keyed.get("/api/v1/whoami", headers=as_visitor(visitor)).json() == {
        "principal": f"visitor:{visitor}"
    }
    malformed = keyed.get("/api/v1/whoami", headers=as_visitor("not a valid id!"))
    assert malformed.json() == {"principal": "default"}
    no_key = keyed.get("/api/v1/whoami", headers={"x-decisense-visitor": visitor})
    assert no_key.status_code == 401

    open_api = make_client()  # no API key: local use, the header means nothing
    assert open_api.get("/api/v1/whoami", headers={"x-decisense-visitor": visitor}).json() == {
        "principal": "anonymous"
    }


def test_each_visitor_sees_only_their_own_data(make_client: MakeClient) -> None:
    client = make_client(api_key=KEY)
    alice, bob = as_visitor("visitor-alice"), as_visitor("visitor-bob")
    created = upload(client, alice)
    assert created.status_code == 201
    dataset_id = created.json()["dataset"]["id"]

    mine = client.get("/api/v1/datasets", headers=alice).json()["datasets"]
    assert [d["id"] for d in mine] == [dataset_id]
    assert client.get("/api/v1/datasets", headers=bob).json()["datasets"] == []
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=bob).status_code == 404
    assert client.delete(f"/api/v1/datasets/{dataset_id}", headers=bob).status_code == 404
    session = client.post("/api/v1/sessions", json={"dataset_id": dataset_id}, headers=bob)
    assert session.status_code == 404
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=alice).status_code == 200


def test_uploads_are_limited_per_client_address(make_client: MakeClient) -> None:
    client = make_client(api_key=KEY, rate_limit_datasets_per_hour=2)
    first = as_visitor("visitor-alice", ip="203.0.113.7")
    assert upload(client, first).status_code == 201
    assert upload(client, first).status_code == 201
    refused = upload(client, as_visitor("visitor-new-id", ip="203.0.113.7"))  # a fresh cookie
    assert refused.status_code == 429
    error = refused.json()["error"]
    assert error["code"] == "rate_limited"
    assert 0 < error["details"]["retry_after_seconds"] <= 3600
    assert upload(client, as_visitor("visitor-bob", ip="198.51.100.4")).status_code == 201


def test_questions_are_limited_per_client_address(make_client: MakeClient) -> None:
    client = make_client(api_key=KEY, rate_limit_analyses_per_hour=1, run_analyses_inline=True)
    headers = as_visitor("visitor-alice", ip="203.0.113.7")
    dataset_id = upload(client, headers).json()["dataset"]["id"]
    session = client.post("/api/v1/sessions", json={"dataset_id": dataset_id}, headers=headers)
    path = f"/api/v1/sessions/{session.json()['id']}/questions"
    assert (
        client.post(path, json={"question": "Total revenue?"}, headers=headers).status_code == 202
    )
    again = client.post(path, json={"question": "Total units?"}, headers=headers)
    assert again.status_code == 429


def test_without_an_api_key_the_forwarded_address_is_ignored(make_client: MakeClient) -> None:
    client = make_client(rate_limit_datasets_per_hour=1)
    files = {"file": ("sales.csv", CSV, "text/csv")}
    first = client.post(
        "/api/v1/datasets", files=files, headers={"x-decisense-client-ip": "1.1.1.1"}
    )
    assert first.status_code == 201
    spoofed = client.post(
        "/api/v1/datasets", files=files, headers={"x-decisense-client-ip": "2.2.2.2"}
    )
    assert spoofed.status_code == 429  # a caller cannot pick a new address to escape the limit


def test_the_limit_is_a_rolling_hour_and_zero_means_none() -> None:
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    limiter.hit("a")
    now[0] = 10.0
    limiter.hit("a")
    with pytest.raises(RateLimitedError):
        limiter.hit("a")
    limiter.hit("b")  # counted per client
    now[0] = 3600.0  # the first hit has left the window, the second has not
    limiter.hit("a")
    with pytest.raises(RateLimitedError):
        limiter.hit("a")

    unlimited = RateLimiter(0)
    for _ in range(1000):
        unlimited.hit("a")
