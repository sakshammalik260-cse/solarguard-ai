"""Phase 7 diagnostics: synthetic sampling plus optional trusted-artifact HTTP checks."""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.diagnostics import finite, sample


def test_deterministic_sample_keeps_selected_zero_and_extreme_rows() -> None:
    frame = pd.DataFrame(
        {"actual_power": [0, 1, 2, 3, 4, 5, 6], "residual": [0, 1, 2, 3, 4, 5, -900]}
    )
    selected = sample(frame, 3)
    assert selected["actual_power"].tolist() == [0, 3, 6]
    assert selected["residual"].tolist() == [0, 3, -900]
    assert len(frame) == 7  # Sampling must not alter the eligible population.
    assert sample(frame, 3).equals(sample(frame, 3))
    assert finite(np.nan) is None
    assert finite(float("inf")) is None


@pytest.mark.skipif(
    os.environ.get("SOLARGUARD_PHASE5_REAL_TEST") != "1",
    reason="Set SOLARGUARD_PHASE5_REAL_TEST=1 for trusted local artifacts",
)
def test_new_routes_strict_json_population_and_partition() -> None:
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        paths = [
            "/api/v1/monitoring/observations?plant_id=4135001&limit=2",
            "/api/v1/monitoring/timeseries?plant_id=4135001&resolution=hour&limit=2",
            "/api/v1/models/M1_plant_1_slr_observed/observations?limit=3",
            "/api/v1/monitoring/residuals?plant_id=4135001&limit=3",
            "/api/v1/monitoring/calibration?plant_id=4135001",
            "/api/v1/monitoring/availability-grid?plant_id=4135001&limit=2",
        ]
        for path in paths:
            response = client.get(path)
            assert response.status_code == 200, (path, response.text)
            json.loads(
                response.text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))
            )
            assert response.json()["artifact_provenance"]["snapshot_id"]
        series = client.get(paths[1]).json()
        assert series["eligible_observations"] <= series["possible_observations"]
        assert all(
            len(
                {
                    point[field] is None
                    for field in ("actual_power", "observed_prediction", "reference_prediction")
                }
            )
            == 1
            for point in series["items"]
        )
        comparison_path = (
            "/api/v1/monitoring/timeseries?plant_id=4135001&resolution=15min"
            "&start=2020-06-08T10:00:00&end=2020-06-08T10:15:00"
        )
        matched = client.get(comparison_path).json()
        observations = client.get(
            "/api/v1/monitoring/observations?plant_id=4135001&limit=500"
            "&start=2020-06-08T10:00:00&end=2020-06-08T10:15:00"
        ).json()
        rows = [
            row
            for row in observations["items"]
            if all(
                row[field] is not None
                for field in ("actual_power", "observed_prediction", "reference_prediction")
            )
        ]
        point = matched["items"][0]
        assert matched["eligible_observations"] == len(rows)
        assert point["contributing_observations"] == len(rows)
        for field in ("actual_power", "observed_prediction", "reference_prediction"):
            assert point[field] == pytest.approx(sum(row[field] for row in rows))
        sample_first = client.get(paths[2]).json()
        assert sample_first == client.get(paths[2]).json()
        assert sample_first["source_partition"] == "validation"
        assert sample_first["evaluation_partition"] == "validation"
        assert sample_first["sample_count"] <= sample_first["eligible_population_size"]
        model = client.get("/api/v1/models/M1_plant_1_slr_observed").json()
        point = sample_first["items"][0]
        assert point["raw_prediction"] == pytest.approx(
            model["intercept"] + model["coefficients"]["IRRADIATION"] * point["irradiation"]
        )
        assert point["applied_prediction"] == max(0, point["raw_prediction"])
        mlr = client.get("/api/v1/models/M2_plant_1_mlr_observed/observations?limit=2")
        assert mlr.status_code == 200
        assert mlr.json()["sample_count"] == 2
        first_observation = client.get(paths[0]).json()["items"][0]
        assert first_observation["reference_prediction"] is None
        assert first_observation["monitoring_eligible"] is False
        page_two = client.get(
            "/api/v1/monitoring/observations?plant_id=4135001&limit=2&offset=2"
        ).json()
        assert page_two["items"][0] != first_observation
        assert client.get(paths[5]).json()["items"][0]["data_status"] == (
            "recorded_zero_generation"
        )
        calibration = client.get(paths[4]).json()
        assert calibration["source_partition"] == "train"
        assert calibration["sensitivity_partition"] == "validation"
        assert calibration["artifact_provenance"]["analysis_partition"] == (
            "train_and_validation_metadata"
        )
        observed = client.get(
            "/api/v1/monitoring/residuals?plant_id=4135001&residual_type=observed&limit=3"
        ).json()
        assert all(row["residual_threshold"] is None for row in observed["items"])
        assert all(row["positive_reference_deficit"] is None for row in observed["items"])
        training = client.get(
            "/api/v1/models/M1_plant_1_slr_observed/observations?partition=train&limit=2"
        ).json()
        assert training["artifact_provenance"]["analysis_partition"] == "train"
        assert training["source_partition"] == "train"
        assert training["evaluation_partition"] is None
        assert (
            client.get(
                "/api/v1/models/M1_plant_1_slr_observed/observations?partition=test"
            ).status_code
            == 422
        )
        reserved_window = "start=2020-06-12T00:00:00&end=2020-06-13T00:15:00"
        for route in (
            "/api/v1/monitoring/observations",
            "/api/v1/monitoring/timeseries?plant_id=4135001",
            "/api/v1/monitoring/residuals?plant_id=4135001",
            "/api/v1/monitoring/availability-grid",
        ):
            separator = "&" if "?" in route else "?"
            denied = client.get(f"{route}{separator}{reserved_window}")
            assert denied.status_code == 403, (route, denied.text)
            assert denied.json()["error"]["code"] == "RESERVED_PARTITION"
        assert client.get("/api/v1/monitoring/availability-grid?limit=501").status_code == 422
        with ThreadPoolExecutor(max_workers=3) as pool:
            snapshots = list(pool.map(lambda _: client.get(paths[3]).json(), range(3)))
        assert snapshots[0] == snapshots[1] == snapshots[2]
        first_day = {"start": "2020-06-08T00:00:00", "end": "2020-06-09T00:00:00"}
        energy = client.get(
            "/api/v1/analytics/energy?plant_id=4135001"
            "&start=2020-06-08T00:00:00&end=2020-06-09T00:00:00"
        ).json()
        financial = client.post(
            "/api/v1/analytics/financial",
            json={
                **first_day,
                "plant_ids": [4135001],
                "scenarios": {"4135001": {"mode": "watt", "tariff_per_kwh": 0}},
            },
        ).json()
        assert financial["window"] == energy["window"]
        assert financial["plants"][0]["native_power_unit_hours"] == pytest.approx(
            energy["plants"][0]["native_power_unit_hours"]
        )
        assert financial["plants"][0]["hypothetical_financial_impact"] == 0
        assert financial["combined"]["estimated_kwh"] is None
