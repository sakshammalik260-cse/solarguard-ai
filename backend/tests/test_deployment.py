"""Production routing and artifact allowlist regression checks."""

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import main
from app.repositories.deployment_profile import runtime_paths


def test_spa_deep_links_preserve_api_json_errors(tmp_path: Path, monkeypatch) -> None:
    frontend = tmp_path / "dist"
    frontend.mkdir()
    (frontend / "index.html").write_text("<html>SolarGuard demo</html>", encoding="utf-8")
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(
            app_name="SolarGuard AI",
            app_version="0.7.0",
            app_env="production",
            artifact_root=tmp_path,
            artifact_profile="deployment",
            frontend_dist=frontend,
            cors_origins_list=[],
            max_request_body_bytes=1_048_576,
        ),
    )
    with TestClient(main.create_app(), raise_server_exceptions=False) as client:
        for path in (
            "/", "/plants", "/inverters", "/monitoring", "/prediction", "/simulator",
            "/financial", "/mathematics", "/dataset", "/plants/4135001",
        ):
            response = client.get(path)
            assert response.status_code == 200
            assert "SolarGuard demo" in response.text
        for method in (client.get, client.post):
            response = method("/api/v1/unknown")
            assert response.status_code == 404
            assert response.headers["content-type"].startswith("application/json")
            assert response.json()["error"]["code"] == "NOT_FOUND"
        assert client.get("/api/v1/readiness").status_code == 503
        assert client.get("/missing.js").status_code == 404


def test_deployment_inventory_excludes_reserved_and_merged_data() -> None:
    registry = {"models": {"M1": {"artifact_filename": "M1.joblib"}}}
    monitoring = {"generated_file_sha256": {"plant_summary.json": "A" * 64}}
    paths = runtime_paths(registry, monitoring)
    assert "data/processed/train.csv" in paths
    assert "data/processed/validation.csv" in paths
    assert "models/phase3/M1.joblib" in paths
    assert "data/processed/test.csv" not in paths
    assert "data/processed/solar_merged_all.csv" not in paths
