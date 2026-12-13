"""Explicit integration checks for independently generated public-demo artifacts."""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.main import create_app
from app.repositories.artifacts import ArtifactRepository, sha256
from app.repositories.deployment_profile import runtime_paths
from ml.inference.predictor import SolarPowerPredictor

pytestmark = pytest.mark.skipif(
    os.environ.get("SOLARGUARD_PUBLIC_DEMO_TEST") != "1",
    reason="Set SOLARGUARD_PUBLIC_DEMO_TEST=1 after building synthetic demo artifacts",
)

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "deployment/public_demo/artifacts"
BASE = "/api/v1"


def test_demo_bundle_inventory_and_independent_provenance() -> None:
    manifest = json.loads((BUNDLE / "deployment_manifest.json").read_text(encoding="utf-8"))
    registry = json.loads((BUNDLE / "models/phase3/model_registry.json").read_text())
    monitoring = json.loads((BUNDLE / "reports/phase4/monitoring_manifest.json").read_text())
    assert manifest["profile"] == "public-synthetic-demo"
    assert manifest["synthetic"] is True
    assert manifest["seed"] == 26013
    assert manifest["fictional_plants"] == ["Aster", "Boreal"]
    assert set(manifest["file_sha256"]) == set(runtime_paths(registry, monitoring))
    assert len(manifest["file_sha256"]) == 37
    actual_files = {
        path.relative_to(BUNDLE).as_posix() for path in BUNDLE.rglob("*") if path.is_file()
    }
    assert actual_files == {*manifest["file_sha256"], "deployment_manifest.json"}
    for relative, digest in manifest["file_sha256"].items():
        assert sha256(BUNDLE / relative) == digest
    assert not (BUNDLE / "data/raw").exists()
    assert not (BUNDLE / "data/processed/test.csv").exists()
    assert not (BUNDLE / "reports/phase8").exists()
    repo = ArtifactRepository(BUNDLE, profile="demo")
    repo.validate()
    assert repo.ready
    assert [len(repo.roster[pid]) for pid in sorted(repo.roster)] == [4, 4]


def test_public_edition_rejects_academic_artifact_profile() -> None:
    with pytest.raises(ValidationError, match="APP_EDITION must match"):
        Settings(app_edition="public_demo", artifact_profile="deployment")
    with pytest.raises(ValidationError, match="APP_EDITION must match"):
        Settings(app_edition="academic", artifact_profile="demo")


def test_all_demo_api_operations_and_scientific_guards(monkeypatch) -> None:
    monkeypatch.setenv("ARTIFACT_PROFILE", "demo")
    monkeypatch.setenv("ARTIFACT_ROOT", str(BUNDLE))
    get_settings.cache_clear()
    try:
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            model_id = "DEMO_M1_plant_1_slr_observed"
            get_paths = [
                "health", "readiness", "dashboard/overview", "plants", "plants/4135001",
                "plants/4135001/inverters", "models", f"models/{model_id}",
                "generation/timeseries?plant_id=4135001", "monitoring/summary",
                "monitoring/events", "monitoring/availability", "analytics/energy",
                "dataset/summary", "monitoring/observations",
                "monitoring/timeseries?plant_id=4135001",
                f"models/{model_id}/observations", "monitoring/residuals?plant_id=4135001",
                "monitoring/calibration", "monitoring/availability-grid",
            ]
            for path in get_paths:
                response = client.get(f"{BASE}/{path}")
                assert response.status_code == 200, (path, response.text)
                payload = response.json()
                if path not in ("health", "readiness"):
                    assert payload["artifact_provenance"]["edition"] == "synthetic_demo"
                    assert payload["artifact_provenance"]["snapshot_id"].startswith("demo-")
            posts = [
                ("predict", {"plant_id": 4135001, "features": {"IRRADIATION": 0.5}}),
                ("predict/batch", {"plant_id": 4135001, "rows": [{"IRRADIATION": 0.5}]}),
                ("analytics/financial", {}),
                ("simulator", {"plant_id": 4135001,
                               "baseline": {"IRRADIATION": 0.4},
                               "modified": {"IRRADIATION": 0.5}}),
            ]
            for path, body in posts:
                response = client.post(f"{BASE}/{path}", json=body)
                assert response.status_code == 200, (path, response.text)
                assert response.json()["artifact_provenance"]["edition"] == "synthetic_demo"
            assert len(get_paths) + len(posts) == 24
            plants = client.get(f"{BASE}/plants").json()["items"]
            assert [item["label"] for item in plants] == [
                "Aster Fictional Plant", "Boreal Fictional Plant"
            ]
            models = client.get(f"{BASE}/models").json()["items"]
            assert all(item["model_id"].startswith("DEMO_") for item in models)
            assert all(item["model_version"].startswith("demo-") for item in models)
            prediction = client.post(
                f"{BASE}/predict", json={"plant_id": 4135001, "features": {"IRRADIATION": 0.5}}
            ).json()
            direct = SolarPowerPredictor.from_registry(
                "M1_plant_1_slr_observed", BUNDLE / "models/phase3", expected_plant_id=4135001
            ).predict({"IRRADIATION": 0.5})
            assert prediction["model_id"] == model_id
            assert prediction["applied_prediction"] == pytest.approx(
                direct.predictions_applied[0]
            )
            assert prediction["artifact_provenance"]["analysis_partition"] == "interactive_input"
            financial = client.post(f"{BASE}/analytics/financial", json={}).json()
            assert all(item["estimated_kwh"] is None for item in financial["plants"])
            assert all(
                item["hypothetical_financial_impact"] is None
                for item in financial["plants"]
            )
            assert financial["combined"]["estimated_kwh"] is None
            one_plant = client.post(
                f"{BASE}/analytics/financial",
                json={"scenarios": {"4135001": {"mode": "watt", "tariff_per_kwh": 8}}},
            ).json()
            assert one_plant["combined"]["estimated_kwh"] is None
            explicit = client.post(
                f"{BASE}/analytics/financial",
                json={"scenarios": {
                    "4135001": {"mode": "watt", "tariff_per_kwh": 8},
                    "4136001": {"mode": "watt", "tariff_per_kwh": 8},
                }},
            ).json()
            assert explicit["combined"]["estimated_kwh"] == pytest.approx(
                sum(item["estimated_kwh"] for item in explicit["plants"])
            )
            summary = client.get(f"{BASE}/monitoring/summary").json()
            report = json.loads((BUNDLE / "reports/phase4/plant_summary.json").read_text())[
                "overall"
            ]
            assert summary["observation_count"] == report["observation_count"]
            assert summary["monitoring_eligible_count"] == report["eligible_count"]
            assert summary["unique_affected_observations"] == report[
                "unique_observations_with_any_signal"
            ]
            assert summary["unique_affected_observations"] > 0
            assert summary["unique_affected_observations"] <= sum(summary["signals"].values())
            assert (
                summary["multiple_signal_observations"]
                <= summary["unique_affected_observations"]
            )
            assert client.get(f"{BASE}/models/M1_plant_1_slr_observed").status_code == 404
            assert client.get(
                f"{BASE}/generation/timeseries?plant_id=4135001"
                "&start=2020-06-13T00:00:00&end=2020-06-13T01:00:00"
            ).status_code == 403
            reserved = "start=2020-06-13T00:00:00&end=2020-06-13T01:00:00"
            for route in (
                "monitoring/summary", "monitoring/events", "monitoring/availability",
                "analytics/energy", "monitoring/observations",
                "monitoring/timeseries?plant_id=4135001",
                "monitoring/residuals?plant_id=4135001", "monitoring/availability-grid",
            ):
                separator = "&" if "?" in route else "?"
                assert client.get(f"{BASE}/{route}{separator}{reserved}").status_code == 403
            assert client.get(
                f"{BASE}/models/{model_id}/observations?partition=test"
            ).status_code in (403, 422)
    finally:
        get_settings.cache_clear()
