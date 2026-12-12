"""API behavior with synthetic in-memory fixtures and no project artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.v1.endpoints import get_repo
from app.main import create_app
from app.repositories.artifacts import ArtifactRepository
from ml.inference.predictor import SolarPowerPredictor


class LinearEstimator:
    def predict(self, matrix):
        return np.asarray(matrix)[:, 0] * 100


@pytest.fixture
def client(tmp_path: Path):
    repo = ArtifactRepository(tmp_path)
    repo.ready = True
    repo.snapshot_id = "fixture"
    repo.roster = {4135001: ["A", "B"], 4136001: ["C"]}
    metadata = {
        "model_id": "M1_plant_1_slr_observed",
        "plant_id": 4135001,
        "model_type": "simple_linear_regression",
        "training_objective": "observed_generation",
        "feature_names": ["IRRADIATION"],
        "training_feature_ranges": {"IRRADIATION": {"min": 0.0, "max": 1.0}},
        "post_processing_policy": "clip_zero",
        "model_version": "0.3.0",
        "equation": "AC_POWER = 100 * IRRADIATION",
    }
    repo.registry = {"models": {metadata["model_id"]: metadata}}
    repo.predictors[metadata["model_id"]] = SolarPowerPredictor(LinearEstimator(), metadata)
    timestamps = pd.date_range("2020-06-08 08:00", periods=3, freq="15min")
    observations = pd.DataFrame(
        [
            {
                "DATE_TIME": t,
                "PLANT_ID": 4135001,
                "INVERTER_ID": inv,
                "AC_POWER": value,
                "monitoring_eligible": True,
                "energy_eligible_endpoint": True,
                "eligibility_reason": "eligible",
                "residual_threshold": -1.0,
                "statistical_deviation": t == timestamps[1],
                "reference_gap": t == timestamps[1],
                "zero_output": False,
            }
            for t, inv, value in [
                (timestamps[0], "A", 10.0),
                (timestamps[1], "A", 20.0),
                (timestamps[2], "A", 30.0),
                (timestamps[0], "B", 5.0),
            ]
        ]
    )
    ledger = pd.DataFrame(
        [
            {
                "PLANT_ID": pid,
                "INVERTER_ID": inv,
                "start_timestamp": left,
                "end_timestamp": right,
                "coverage_status": "covered" if inv == "A" else "excluded_missing_endpoint",
                "native_deficit_power_unit_hours": 1.0 if inv == "A" else np.nan,
                "statistical_flagged_native_hours": 0.0 if inv == "A" else np.nan,
                "persistent_event_native_hours": 0.0 if inv == "A" else np.nan,
                "persistent_event_interval": False,
            }
            for pid, inv in [(4135001, "A"), (4135001, "B"), (4136001, "C")]
            for left, right in zip(timestamps[:-1], timestamps[1:], strict=True)
        ]
    )
    events = pd.DataFrame(
        [
            {
                "event_id": "EV1",
                "signal_type": "reference_gap",
                "PLANT_ID": 4135001,
                "INVERTER_ID": "A",
                "start_timestamp": timestamps[0],
                "confirmation_timestamp": timestamps[2],
                "last_observed_timestamp": timestamps[2],
                "observation_count": 3,
                "elapsed_duration_minutes": 30,
                "termination_reason": "window_end",
            }
        ]
    )
    availability = pd.DataFrame(
        [
            {
                "DATE_TIME": t,
                "PLANT_ID": 4135001,
                "INVERTER_ID": inv,
                "generation_present": inv == "A" or t == timestamps[0],
                "merged_modeling_present": inv == "A" or t == timestamps[0],
                "data_status": "recorded_zero_generation"
                if inv == "A" and t == timestamps[0]
                else "missing_inverter_generation_observation"
                if inv == "B" and t != timestamps[0]
                else "available",
            }
            for t in timestamps
            for inv in ("A", "B")
        ]
    )
    tables = {
        "validation": observations,
        "observations": observations,
        "events": events,
        "ledger": ledger,
        "availability": availability,
    }
    repo.table = lambda kind: tables[kind].copy()
    app = create_app(artifact_root=tmp_path)
    app.dependency_overrides[get_repo] = lambda: repo
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_degraded_startup_keeps_health_and_docs(tmp_path: Path) -> None:
    with TestClient(create_app(artifact_root=tmp_path), raise_server_exceptions=False) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/docs").status_code == 200
        assert client.get("/api/openapi.json").status_code == 200
        readiness = client.get("/api/v1/readiness")
        assert readiness.status_code == 503
        assert readiness.json()["error"]["code"] == "ARTIFACT_UNAVAILABLE"
        assert client.get("/api/v1/dashboard/overview").status_code == 503


def test_prediction_batch_domain_and_simulation(client: TestClient) -> None:
    one = client.post(
        "/api/v1/predict", json={"plant_id": 4135001, "features": {"IRRADIATION": 0.5}}
    )
    assert one.status_code == 200
    assert one.json()["applied_prediction"] == 50
    batch = client.post(
        "/api/v1/predict/batch",
        json={"plant_id": 4135001, "rows": [{"IRRADIATION": 0.5}, {"IRRADIATION": 0.7}]},
    )
    assert batch.status_code == 200
    assert [item["applied_prediction"] for item in batch.json()["items"]] == [50, 70]
    assert (
        client.post(
            "/api/v1/predict/batch",
            json={"plant_id": 4135001, "rows": [{"IRRADIATION": 0.5}] * 500},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/predict/batch",
            json={"plant_id": 4135001, "rows": [{"IRRADIATION": 0.5}] * 501},
        ).status_code
        == 422
    )
    invalid = client.post(
        "/api/v1/predict/batch",
        json={"plant_id": 4135001, "rows": [{"IRRADIATION": 0.5}, {"IRRADIATION": 2.0}]},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error"]["details"]["rows"][0]["index"] == 1
    for value in (True, "0.5", None):
        assert (
            client.post(
                "/api/v1/predict", json={"plant_id": 4135001, "features": {"IRRADIATION": value}}
            ).status_code
            == 422
        )
    simulation = client.post(
        "/api/v1/simulator",
        json={
            "plant_id": 4135001,
            "baseline": {"IRRADIATION": 0},
            "modified": {"IRRADIATION": 0.5},
        },
    )
    assert simulation.status_code == 200
    assert simulation.json()["percentage_change"] is None


def test_timeseries_monitoring_events_availability_and_energy(client: TestClient) -> None:
    base = "start=2020-06-08T08:00:00&end=2020-06-08T08:45:00"
    series = client.get(f"/api/v1/generation/timeseries?plant_id=4135001&{base}&resolution=hour")
    assert series.status_code == 200
    point = series.json()["items"][0]
    assert point["power_native"] == pytest.approx((15 + 20 + 30) / 3)
    assert point["observed_timestamp_count"] == 3
    assert point["aggregation"] == "temporal_mean_of_timestamp_power"
    mean = client.get(
        f"/api/v1/generation/timeseries?plant_id=4135001&{base}&resolution=hour"
        "&aggregation=mean_inverter"
    ).json()["items"][0]
    assert mean["power_native"] == pytest.approx((7.5 + 20 + 30) / 3)
    missing = client.get(
        "/api/v1/generation/timeseries?plant_id=4135001"
        "&start=2020-06-08T08:45:00&end=2020-06-08T09:00:00&resolution=15min"
    ).json()["items"][0]
    assert missing["power_native"] is None
    assert missing["observed_timestamp_count"] == 0
    assert (
        client.get(
            "/api/v1/generation/timeseries?plant_id=4135001&start=2020-06-13T00:00:00&end=2020-06-13T01:00:00"
        ).status_code
        == 403
    )
    cross = client.get(
        "/api/v1/generation/timeseries?plant_id=4135001"
        "&start=2020-06-07T23:00:00&end=2020-06-08T01:00:00"
    )
    assert cross.status_code == 422
    assert cross.json()["error"]["code"] == "INVALID_WINDOW"
    summary = client.get(f"/api/v1/monitoring/summary?plant_id=4135001&{base}").json()
    assert summary["observation_count"] == 4
    assert summary["unique_affected_observations"] == 1
    assert summary["multiple_signal_observations"] == 1
    event = client.get(
        "/api/v1/monitoring/events?start=2020-06-08T08:15:00&end=2020-06-08T08:45:00&semantics=overlaps"
    ).json()["items"][0]
    assert event["event_id"] == "EV1"
    assert event["began_before_window"] is True
    assert event["start_timestamp"] == "2020-06-08T08:00:00"
    assert event["overlap_duration_minutes"] == 15
    available = client.get(f"/api/v1/monitoring/availability?plant_id=4135001&{base}").json()
    assert available["expected_observations"] == 6
    assert available["recorded_zero_generation"] == 1
    assert available["missing_inverter_observation"] == 2
    power = client.get(f"/api/v1/analytics/energy?{base}").json()
    assert sum(item["possible_inverter_intervals"] for item in power["plants"]) == 6
    assert sum(item["covered_inverter_intervals"] for item in power["plants"]) == 2
    assert power["plants"][1]["native_power_unit_hours"] is None


def test_financial_defaults_and_validation(client: TestClient) -> None:
    body = {"start": "2020-06-08T08:00:00", "end": "2020-06-08T08:45:00"}
    native = client.post("/api/v1/analytics/financial", json=body)
    assert native.status_code == 200
    assert all(item["estimated_kwh"] is None for item in native.json()["plants"])
    assert native.json()["combined"]["estimated_kwh"] is None
    one = client.post(
        "/api/v1/analytics/financial",
        json={
            **body,
            "plant_ids": [4135001],
            "scenarios": {"4135001": {"mode": "watt", "tariff_per_kwh": 8}},
        },
    )
    assert one.status_code == 200
    assert one.json()["combined"]["estimated_kwh"] is None
    assert (
        client.post(
            "/api/v1/analytics/financial", json={**body, "plant_ids": [4135001, 4135001]}
        ).status_code
        == 422
    )
    assert (
        client.post("/api/v1/analytics/financial", json={**body, "plant_ids": []}).status_code
        == 422
    )
    overflow = client.post(
        "/api/v1/analytics/financial",
        json={
            **body,
            "scenarios": {
                "4135001": {
                    "mode": "custom",
                    "conversion_kw_per_native_unit": 1e308,
                    "tariff_per_kwh": 1e308,
                }
            },
        },
    )
    assert overflow.status_code == 422


def test_request_size_and_stable_errors(client: TestClient) -> None:
    response = client.post(
        "/api/v1/predict",
        content=(part for part in [b"x" * 700000, b"x" * 700000]),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"
    assert response.headers["X-Request-ID"] == response.json()["request_id"]
    error = client.get("/api/v1/plants/1")
    assert error.status_code == 404
    assert error.json()["error"]["code"] == "UNKNOWN_PLANT"
