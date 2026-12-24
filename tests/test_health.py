"""Tests for /health, /ready, and correlation ID header propagation."""

from httpx import AsyncClient


async def test_health_endpoint_returns_ok(async_client: AsyncClient) -> None:
    response = await async_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "cognisolve-ai-engine"
    assert body["environment"] == "test"
    assert response.headers.get("X-Correlation-ID")


async def test_ready_endpoint_works_without_external_credentials(async_client: AsyncClient) -> None:
    response = await async_client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    statuses = {check["name"]: check["status"] for check in body["checks"]}
    assert statuses["configuration"] == "ready"
    assert statuses["gemini_provider"] == "not_configured"
    assert statuses["openai_provider"] == "not_configured"
    assert statuses["langfuse"] == "disabled"


async def test_correlation_id_header_is_preserved(async_client: AsyncClient) -> None:
    custom_id = "req-corr-12345"
    response = await async_client.get("/health", headers={"X-Correlation-ID": custom_id})
    assert response.status_code == 200
    assert response.headers["X-Correlation-ID"] == custom_id
