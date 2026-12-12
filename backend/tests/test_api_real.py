"""Optional read-only integration against locally verified Phase 3–4 artifacts."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.repositories import artifacts as artifact_module
from app.repositories.artifacts import ArtifactFailure, ArtifactRepository
from ml.inference.predictor import SolarPowerPredictor

pytestmark = pytest.mark.skipif(
    os.environ.get("SOLARGUARD_PHASE5_REAL_TEST") != "1",
    reason="Set SOLARGUARD_PHASE5_REAL_TEST=1 to verify trusted local artifacts",
)


def test_all_eighteen_routes_and_reconciliation() -> None:
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        get_paths = [
            "/api/v1/health",
            "/api/v1/readiness",
            "/api/v1/dashboard/overview",
            "/api/v1/plants",
            "/api/v1/plants/4135001",
            "/api/v1/plants/4135001/inverters",
            "/api/v1/models",
            "/api/v1/models/M1_plant_1_slr_observed",
            "/api/v1/generation/timeseries?plant_id=4135001",
            "/api/v1/monitoring/summary",
            "/api/v1/monitoring/events",
            "/api/v1/monitoring/availability",
            "/api/v1/analytics/energy",
            "/api/v1/dataset/summary",
        ]
        for path in get_paths:
            response = client.get(path)
            assert response.status_code == 200, (path, response.text)
            json.loads(
                response.text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))
            )
            if path not in ("/api/v1/health", "/api/v1/readiness"):
                expected = (
                    "train_and_validation_metadata"
                    if path
                    in (
                        "/api/v1/models",
                        "/api/v1/models/M1_plant_1_slr_observed",
                        "/api/v1/dataset/summary",
                    )
                    else "validation"
                )
                assert response.json()["artifact_provenance"]["analysis_partition"] == expected
        prediction = client.post(
            "/api/v1/predict", json={"plant_id": 4135001, "features": {"IRRADIATION": 0.5}}
        )
        assert prediction.status_code == 200
        assert prediction.json()["artifact_provenance"]["analysis_partition"] == (
            "interactive_input"
        )
        assert prediction.json()["artifact_provenance"]["model_training_partition"] == "train"
        direct = SolarPowerPredictor.from_registry(
            "M1_plant_1_slr_observed", Path("models/phase3"), expected_plant_id=4135001
        ).predict({"IRRADIATION": 0.5})
        assert prediction.json()["applied_prediction"] == pytest.approx(
            direct.predictions_applied[0]
        )
        for path, body in [
            ("/api/v1/predict/batch", {"plant_id": 4135001, "rows": [{"IRRADIATION": 0.5}]}),
            ("/api/v1/analytics/financial", {}),
            (
                "/api/v1/simulator",
                {
                    "plant_id": 4135001,
                    "baseline": {"IRRADIATION": 0.4},
                    "modified": {"IRRADIATION": 0.5},
                },
            ),
        ]:
            response = client.post(path, json=body)
            assert response.status_code == 200, (path, response.text)
            if path in ("/api/v1/predict/batch", "/api/v1/simulator"):
                assert response.json()["artifact_provenance"]["analysis_partition"] == (
                    "interactive_input"
                )
                assert response.json()["artifact_provenance"]["model_training_partition"] == (
                    "train"
                )
        train_history = client.get(
            "/api/v1/generation/timeseries?plant_id=4135001"
            "&start=2020-05-15T00:00:00&end=2020-05-15T01:00:00"
        )
        assert train_history.status_code == 200
        assert train_history.json()["artifact_provenance"]["analysis_partition"] == "train"
        cross_partition = client.get(
            "/api/v1/generation/timeseries?plant_id=4135001"
            "&start=2020-06-07T23:00:00&end=2020-06-08T01:00:00"
        )
        assert cross_partition.status_code == 422
        assert cross_partition.json()["error"]["code"] == "INVALID_WINDOW"
        assert (
            client.get("/api/v1/generation/timeseries?plant_id=4135001").json()[
                "artifact_provenance"
            ]["analysis_partition"]
            == "validation"
        )
        assert client.get("/api/v1/models/M1_plant_1_slr_observed").json()["artifact_provenance"][
            "analysis_partition"
        ] == ("train_and_validation_metadata")
        model_detail = client.get("/api/v1/models/M1_plant_1_slr_observed").json()
        assert model_detail["training_partition"] == "train"
        assert model_detail["validation_metrics_partition"] == "validation"
        dataset_detail = client.get("/api/v1/dataset/summary").json()
        assert dataset_detail["source_partitions"] == ["train", "validation"]
        financial = client.post("/api/v1/analytics/financial", json={}).json()
        assert all(item["estimated_kwh"] is None for item in financial["plants"])
        assert all(item["hypothetical_financial_impact"] is None for item in financial["plants"])
        assert financial["combined"]["estimated_kwh"] is None
        assert financial["artifact_provenance"]["analysis_partition"] == "validation"
        assert financial["scenario_assumptions_are_hypothetical"] is True
        explicit = client.post(
            "/api/v1/analytics/financial",
            json={
                "scenarios": {
                    "4135001": {"mode": "watt", "tariff_per_kwh": 8},
                    "4136001": {"mode": "watt", "tariff_per_kwh": 8},
                }
            },
        ).json()
        assert explicit["combined"]["estimated_kwh"] == pytest.approx(
            sum(item["estimated_kwh"] for item in explicit["plants"])
        )
        assert explicit["scenario_assumptions_are_hypothetical"] is True
        assert explicit["combined"]["hypothetical_financial_impact"] == pytest.approx(
            sum(item["hypothetical_financial_impact"] for item in explicit["plants"])
        )
        dashboard = client.get("/api/v1/dashboard/overview").json()
        assert dashboard["validation_observation_count"] == 21120
        assert dashboard["monitoring_eligible_count"] == 10010
        assert dashboard["unique_affected_observations"] == 2143
        assert dashboard["multiple_signal_observations"] == 776
        assert sum(dashboard["persistent_events_by_signal"].values()) == 283
        assert (
            sum(item["covered_inverter_intervals"] for item in dashboard["energy"]["plants"])
            == 9768
        )
        assert (
            sum(item["possible_inverter_intervals"] for item in dashboard["energy"]["plants"])
            == 21076
        )
        assert (
            sum(item["unique_persistent_event_intervals"] for item in dashboard["energy"]["plants"])
            == 1103
        )
        openapi = client.get("/api/openapi.json")
        assert openapi.status_code == 200
        specification = openapi.json()
        assert specification["info"]["version"] == "0.5.0"
        assert len([path for path in specification["paths"] if path.startswith("/api/v1/")]) == 18
        assert (
            "model_training_partition"
            in specification["components"]["schemas"]["Provenance"]["properties"]
        )
        assert (
            "source_partitions"
            in specification["components"]["schemas"]["DatasetResponse"]["properties"]
        )

        def check_references(value):
            if isinstance(value, dict):
                if "$ref" in value:
                    assert value["$ref"].startswith("#/components/schemas/")
                    assert value["$ref"].split("/")[-1] in specification["components"]["schemas"]
                for nested in value.values():
                    check_references(nested)
            elif isinstance(value, list):
                for nested in value:
                    check_references(nested)

        check_references(specification)
        registry = client.app.state.artifacts.registry["models"]
        for model_id, entry in registry.items():
            detail = client.get(f"/api/v1/models/{model_id}")
            assert detail.status_code == 200
            assert detail.json()["equation"] == entry["equation"]
            assert detail.json()["coefficients"] == entry["coefficients"]
        for pid, model_id in [
            (4135001, "M1_plant_1_slr_observed"),
            (4136001, "M3_plant_2_slr_observed"),
        ]:
            response = client.post(
                "/api/v1/predict",
                json={"plant_id": pid, "model_id": model_id, "features": {"IRRADIATION": 0.5}},
            )
            direct = SolarPowerPredictor.from_registry(
                model_id, Path("models/phase3"), expected_plant_id=pid
            ).predict({"IRRADIATION": 0.5})
            assert response.status_code == 200
            assert response.json()["applied_prediction"] == pytest.approx(
                direct.predictions_applied[0]
            )
        assert (
            client.post(
                "/api/v1/predict",
                json={
                    "plant_id": 4135001,
                    "model_id": "R1_plant_1_slr_operational_ref",
                    "features": {"IRRADIATION": 0},
                },
            ).status_code
            == 422
        )


def test_corruption_and_snapshot_consistency_without_modifying_artifacts(monkeypatch) -> None:
    root = Path.cwd()
    actual_hash = artifact_module.sha256
    target = "energy_deficit_summary.json"
    monkeypatch.setattr(
        artifact_module,
        "sha256",
        lambda path: "0" * 64 if path.name == target else actual_hash(path),
    )
    corrupt_report = ArtifactRepository(root)
    corrupt_report.validate()
    assert corrupt_report.ready is False
    assert corrupt_report.error_code == "ARTIFACT_INVALID"
    monkeypatch.setattr(
        artifact_module,
        "sha256",
        lambda path: (
            "0" * 64 if path.name == "M1_plant_1_slr_observed.joblib" else actual_hash(path)
        ),
    )
    corrupt_model = ArtifactRepository(root)
    corrupt_model.validate()
    assert corrupt_model.ready is False
    assert corrupt_model.error_code == "ARTIFACT_INVALID"
    monkeypatch.setattr(artifact_module, "sha256", actual_hash)
    original_json = ArtifactRepository._json

    def inconsistent_json(self, relative):
        payload = original_json(self, relative)
        if relative == "reports/phase4/monitoring_manifest.json":
            payload["processed_dataset_sha256"] = {
                **payload["processed_dataset_sha256"],
                "train.csv": "0" * 64,
            }
        return payload

    monkeypatch.setattr(ArtifactRepository, "_json", inconsistent_json)
    inconsistent = ArtifactRepository(root)
    inconsistent.validate()
    assert inconsistent.ready is False
    monkeypatch.setattr(ArtifactRepository, "_json", original_json)
    repo = ArtifactRepository(root)
    repo.validate()
    assert repo.ready
    comparison_id = "M2_plant_1_mlr_observed"
    relative = f"models/phase3/{comparison_id}.joblib"
    repo.expected[relative] = "0" * 64
    with pytest.raises(ArtifactFailure, match="checksum"):
        repo.model(comparison_id)
    assert repo.ready is False
    repo = ArtifactRepository(root)
    repo.validate()
    assert repo.ready
    with ThreadPoolExecutor(max_workers=6) as pool:
        loaded = list(pool.map(lambda _: repo.model(comparison_id), range(12)))
    assert len({id(item) for item in loaded}) == 1
