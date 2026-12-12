"""Local Phase 4 artifact, isolation, and availability integration checks."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from ml.monitoring.availability import analyze_availability, build_availability_grid
from ml.monitoring.pipeline import run_phase4_monitoring


def test_availability_distinguishes_missing_and_recorded_zero(tmp_path: Path) -> None:
    audit = {
        "plants": {
            "plant_1": {
                "excluded_generation_observations": [
                    {
                        "DATE_TIME": "2020-06-08 08:15:00",
                        "INVERTER_ID": "A",
                    }
                ],
                "excluded_weather_only_timestamps": [],
            },
            "plant_2": {
                "excluded_generation_observations": [],
                "excluded_weather_only_timestamps": [],
            },
        }
    }
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    frame = pd.DataFrame(
        [
            {
                "DATE_TIME": pd.Timestamp("2020-06-08 08:00"),
                "PLANT_ID": 4135001,
                "INVERTER_ID": "A",
                "AC_POWER": 0.0,
            }
        ]
    )
    report = analyze_availability(
        frame,
        {4135001: ["A"]},
        pd.Timestamp("2020-06-08 08:00"),
        pd.Timestamp("2020-06-08 08:45"),
        path,
    )
    plant = report["plants"]["4135001"]
    assert plant["expected_inverter_slots"] == 3
    assert plant["generation_present_inverter_slots"] == 2
    assert plant["merged_modeling_present_inverter_slots"] == 1
    assert plant["generation_without_weather_rows"] == 1
    assert plant["recorded_zero_generation_rows"] == 1
    grid = build_availability_grid(
        frame,
        {4135001: ["A"]},
        pd.Timestamp("2020-06-08 08:00"),
        pd.Timestamp("2020-06-08 08:45"),
        path,
    )
    assert grid["data_status"].tolist() == [
        "recorded_zero_generation",
        "missing_weather_observation",
        "missing_plant_generation_timestamp",
    ]


def test_reserved_window_is_rejected_before_any_partition_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="validation window"):
        run_phase4_monitoring(
            root=Path.cwd(),
            output_dir=tmp_path,
            window_start="2020-06-13 00:00:00",
            window_end_exclusive="2020-06-14 00:00:00",
        )


@pytest.mark.skipif(
    os.environ.get("SOLARGUARD_PHASE4_REAL_TEST") != "1",
    reason="Set SOLARGUARD_PHASE4_REAL_TEST=1 for the full validation workflow",
)
def test_full_validation_workflow_has_strict_json_and_stable_hashes(tmp_path: Path) -> None:
    first = run_phase4_monitoring(root=Path.cwd(), output_dir=tmp_path / "a", create_figures=False)
    second = run_phase4_monitoring(root=Path.cwd(), output_dir=tmp_path / "b", create_figures=False)
    assert first["manifest"]["generated_file_sha256"] == second["manifest"]["generated_file_sha256"]
    assert first["manifest"]["test_partition_parsed_or_evaluated"] is False
    assert all(item["estimated_kwh"] is None for item in first["financial"])
    assert all(item["hypothetical_financial_impact"] is None for item in first["financial"])
    for path in (tmp_path / "a").glob("*.json"):
        json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
