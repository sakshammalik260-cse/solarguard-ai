"""Smoke tests for the backend health endpoint and CORS configuration."""

from datetime import datetime

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    """GET /api/v1/health returns HTTP 200 and expected typed payload."""
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "SolarGuard AI"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "development"

    parsed_ts = datetime.fromisoformat(payload["timestamp_utc"])
    assert parsed_ts.tzinfo is not None
    assert parsed_ts.utcoffset().total_seconds() == 0


def test_cors_allows_configured_local_origin() -> None:
    """CORS allows configured local Vite dev origin."""
    response = client.get(
        "/api/v1/health",
        headers={"Origin": "http://localhost:5173"},
    )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_blocks_unconfigured_origin() -> None:
    """CORS does not echo unconfigured origins."""
    response = client.get(
        "/api/v1/health",
        headers={"Origin": "https://untrusted.example.com"},
    )

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers
