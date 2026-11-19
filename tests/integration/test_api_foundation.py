from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from decisense.api.context import AppContext, build_context
from decisense.api.deps import Principal
from decisense.api.main import API_PREFIX, create_app
from tests.conftest import make_settings


def test_health_reports_components(ctx: AppContext) -> None:
    client = TestClient(create_app(context=ctx))
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "sqlite:up"
    assert body["llm_provider"] == "none"
    assert body["tools"] == 13
    assert body["tool_transport"] == "mcp"
    assert response.headers["x-request-id"].startswith("req_")


def test_request_id_is_echoed_when_safe_and_replaced_when_not(ctx: AppContext) -> None:
    client = TestClient(create_app(context=ctx))
    echoed = client.get("/api/v1/health", headers={"x-request-id": "abc-123"})
    assert echoed.headers["x-request-id"] == "abc-123"
    hostile = client.get("/api/v1/health", headers={"x-request-id": "bad id with spaces"})
    assert hostile.headers["x-request-id"].startswith("req_")


def test_unknown_route_uses_the_error_envelope(ctx: AppContext) -> None:
    client = TestClient(create_app(context=ctx))
    response = client.get("/api/v1/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    assert response.json()["error"]["request_id"]


def test_api_key_is_enforced_when_configured(tmp_path: Path) -> None:
    context = build_context(make_settings(tmp_path, api_key="s3cret"))
    app = create_app(context=context)

    @app.get(f"{API_PREFIX}/whoami")
    def whoami(principal: Principal) -> dict[str, str]:
        return {"principal": principal}

    client = TestClient(app)
    assert client.get("/api/v1/whoami").status_code == 401
    assert client.get("/api/v1/whoami", headers={"x-api-key": "wrong"}).status_code == 401
    ok = client.get("/api/v1/whoami", headers={"x-api-key": "s3cret"})
    assert ok.status_code == 200
    assert ok.json() == {"principal": "default"}
    context.close()


def test_tool_catalog_endpoint_matches_the_registry(ctx: AppContext) -> None:
    client = TestClient(create_app(context=ctx))
    response = client.get("/api/v1/tools")
    assert response.status_code == 200
    tools = {tool["name"]: tool for tool in response.json()["tools"]}
    assert set(tools) == set(ctx.registry.names())
    forecast = tools["forecast"]
    assert forecast["agents"] == ["ml_analyst"]
    assert forecast["version"] == "1.0.0"
    assert "dataset_id" in forecast["input_schema"]["required"]
    assert "selected_model" in forecast["output_schema"]["properties"]
