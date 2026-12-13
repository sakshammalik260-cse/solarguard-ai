"""Phase 8 gate and arithmetic fixtures; no reserved or production CSV parsing."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.analytics.energy import integrate_deficits
from ml.analytics.financial import FinancialScenario, calculate_financial_scenario
from ml.inference.predictor import SolarPowerPredictor
from ml.validation.protocol import serialized_protocol
from ml.validation.reports import model_metrics, validate_partition_frame, write_reports
from scripts.run_phase8_validation import approval_is_valid


def test_approval_record_binds_partition_protocol_and_source(tmp_path: Path) -> None:
    path = tmp_path / "approval.json"
    fingerprint = "A" * 64
    source = "B" * 40
    assert not approval_is_valid(None, fingerprint, source)
    record = {
        "approved_partition": "test",
        "protocol_sha256": fingerprint,
        "source_git_commit": source,
        "owner_authorization_reference": "owner-review-1",
        "methodology_frozen_before_approval": True,
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    assert approval_is_valid(path, fingerprint, source)
    record["approved_partition"] = "validation"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert not approval_is_valid(path, fingerprint, source)
    assert serialized_protocol({"x": 1}) == b'{\n  "x": 1\n}\n'


def test_partition_validation_rejects_duplicate_and_boundary() -> None:
    protocol = {
        "partition_rules": {
            "train_end_exclusive": "2020-06-08 00:00:00",
            "validation_end_exclusive": "2020-06-13 00:00:00",
            "test_start_inclusive": "2020-06-13 00:00:00",
            "test_end_exclusive": "2020-06-18 00:00:00",
        },
        "partition_metadata": {"partitions": {"validation": {"rows": 2}}},
    }
    frame = pd.DataFrame(
        {
            "DATE_TIME": pd.to_datetime(["2020-06-08 10:00", "2020-06-08 10:15"]),
            "PLANT_ID": [4135001, 4135001],
            "INVERTER_ID": ["A", "A"],
            "IRRADIATION": [0.1, 0.2],
            "AC_POWER": [0.0, 2.0],
            "AMBIENT_TEMPERATURE": [20.0, 20.0],
            "MODULE_TEMPERATURE": [25.0, 25.0],
            "SPLIT": ["validation", "validation"],
            "CONTINUITY_STATUS": ["first", "nominal_15min"],
        }
    )
    validate_partition_frame(frame, "validation", protocol)
    duplicate = frame.copy()
    duplicate.loc[1, "DATE_TIME"] = duplicate.loc[0, "DATE_TIME"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_partition_frame(duplicate, "validation", protocol)
    reserved_time = frame.copy()
    reserved_time.loc[1, "DATE_TIME"] = pd.Timestamp("2020-06-13")
    with pytest.raises(ValueError, match="boundaries"):
        validate_partition_frame(reserved_time, "validation", protocol)


class FixedLine:
    def predict(self, values: np.ndarray) -> np.ndarray:
        return 2 * values[:, 0]


def test_synthetic_model_populations_and_raw_vs_clipped() -> None:
    frame = pd.DataFrame(
        {
            "DATE_TIME": pd.to_datetime(
                ["2020-06-08 00:00", "2020-06-08 00:15", "2020-06-08 00:30"]
            ),
            "PLANT_ID": [4135001] * 3,
            "INVERTER_ID": ["A"] * 3,
            "IRRADIATION": [0.0, 0.02, 0.06],
            "AC_POWER": [0.0, 0.05, 0.0],
        }
    )
    predictor = SolarPowerPredictor(
        FixedLine(),
        {
            "plant_id": 4135001,
            "training_objective": "observed_generation",
            "feature_names": ["IRRADIATION"],
            "training_feature_ranges": {"IRRADIATION": {"min": 0.0, "max": 1.0}},
        },
    )
    metrics, residual = model_metrics(frame, {"fixture": predictor})
    populations = metrics["fixture"]["policies"]["clip_zero"]
    assert populations["all_eligible"]["sample_count"] == 3
    assert populations["irr_gt_0"]["sample_count"] == 2
    assert populations["irr_ge_0.01"]["sample_count"] == 2
    assert populations["irr_ge_0.05"]["sample_count"] == 1
    assert populations["conditional_active_generation_analysis"]["sample_count"] == 1
    assert residual["fixture"]["zero_output_count"] == 2
    assert metrics["fixture"]["feature_domain_coverage"]["eligible_rows"] == 3


def test_frozen_interval_and_hypothetical_arithmetic() -> None:
    frame = pd.DataFrame(
        {
            "DATE_TIME": pd.to_datetime(["2020-06-08 00:00", "2020-06-08 00:15"]),
            "PLANT_ID": [4135001, 4135001],
            "INVERTER_ID": ["A", "A"],
            "positive_reference_deficit": [400.0, 600.0],
            "energy_eligible_endpoint": [True, True],
            "CONTINUITY_STATUS": ["first", "nominal_15min"],
            "statistical_deviation": [False, False],
        }
    )
    ledger, summary = integrate_deficits(
        frame,
        pd.Timestamp("2020-06-08 00:00"),
        pd.Timestamp("2020-06-08 00:30"),
        roster={4135001: ["A"]},
    )
    assert len(ledger) == 1
    assert summary["total_native_power_unit_hours"] == pytest.approx(125)
    native = calculate_financial_scenario(125, FinancialScenario())
    assert native["estimated_kwh"] is None
    assert native["hypothetical_financial_impact"] is None
    assumed = calculate_financial_scenario(
        125, FinancialScenario(mode="watt", tariff_per_kwh=8, currency="INR")
    )
    assert assumed["estimated_kwh"] == pytest.approx(0.125)
    assert assumed["hypothetical_financial_impact"] == pytest.approx(1)


def test_synthetic_report_inventory_and_strict_json(tmp_path: Path) -> None:
    payloads = {
        "phase8_model_metrics.json": {"source_partition": "test", "models": {}, "populations": {}},
        "phase8_generalization_analysis.json": {
            "source_partitions": ["train", "validation", "test"],
            "models": {},
            "conventions": {},
        },
        "phase8_residual_analysis.json": {
            "source_partition": "test",
            "models": {
                "M1_fixture": {"p05": -2, "median": 0, "p95": 2},
                "M3_fixture": {"p05": -3, "median": 1, "p95": 4},
            },
        },
        "phase8_monitoring_summary.json": {
            "source_partition": "test",
            "policy_version": "fixture",
            "signals": {"statistical_deviation": 1, "reference_gap": 2, "zero_output": 0},
            "events": [],
        },
        "phase8_availability_summary.json": {
            "window_start": "fixture",
            "window_end_exclusive": "fixture",
            "plants": {},
        },
        "phase8_energy_summary.json": {
            "possible_inverter_intervals": 1,
            "covered_inverter_intervals": 1,
            "native_by_plant": {"4135001": 125},
        },
        "phase8_financial_scenarios.json": {
            "source_partition": "test",
            "scenario_assumptions_are_hypothetical": True,
            "scenarios": [],
        },
    }
    comparison = [
        {
            "model_id": f"M{model}_fixture",
            "policy": "clip_zero",
            "population": "irr_ge_0.01",
            "validation_rmse": 2.0,
            "test_rmse": 3.0,
        }
        for model in (1, 3)
    ]
    directory = tmp_path / "isolated_phase8_fixture"
    manifest = write_reports(directory, payloads, comparison, "A" * 64, "B" * 40)
    assert len(manifest["generated_file_sha256"]) == 8
    assert len(manifest["figure_file_sha256"]) == 3
    assert len(list(directory.iterdir())) == 10  # Eight reports, manifest and figures directory.
    for path in directory.glob("*.json"):
        json.loads(
            path.read_text(encoding="utf-8"), parse_constant=lambda value: pytest.fail(value)
        )
    with pytest.raises(ValueError, match="already contains files"):
        write_reports(directory, payloads, comparison, "A" * 64, "B" * 40)
