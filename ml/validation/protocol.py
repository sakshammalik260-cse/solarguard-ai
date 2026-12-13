"""Build and verify the pre-evaluation methodology using metadata and byte hashes."""

import hashlib
import json
from pathlib import Path
from typing import Any

SOURCE_COMMIT = "ee38afa18052ca3df89af57ffb3a801ca8e6650c"
PROTOCOL_PATH = Path("docs/scientific_protocol_v0.8.0.json")
FINGERPRINT_PATH = Path("docs/scientific_protocol_v0.8.0.sha256")
METHODOLOGY_FILES = (
    "ml/evaluation/metrics.py",
    "ml/monitoring/config.py",
    "ml/monitoring/performance.py",
    "ml/monitoring/events.py",
    "ml/analytics/energy.py",
    "ml/analytics/financial.py",
    "ml/validation/protocol.py",
    "ml/validation/reports.py",
    "scripts/run_phase8_validation.py",
    "tests/test_preprocessing_integration.py",
    "reports/preprocessing_manifest.json",
    "reports/split_manifest.json",
    "models/phase3/model_registry.json",
    "reports/phase3/model_selection.json",
    "reports/phase3/model_metrics.json",
    "reports/phase3/residual_summary.json",
    "reports/phase4/monitoring_policy.json",
    "reports/phase4/calibration_manifest.json",
    "reports/phase4/monitoring_manifest.json",
)
REPORT_NAMES = (
    "phase8_model_metrics.json",
    "phase8_model_comparison.csv",
    "phase8_generalization_analysis.json",
    "phase8_residual_analysis.json",
    "phase8_monitoring_summary.json",
    "phase8_availability_summary.json",
    "phase8_energy_summary.json",
    "phase8_financial_scenarios.json",
    "phase8_evaluation_manifest.json",
)


def sha256(path: Path) -> str:
    """Hash file bytes; this deliberately does not parse reserved observations."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_protocol(root: Path) -> dict[str, Any]:
    """Snapshot approved decisions without loading any partition CSV as observations."""
    root = root.resolve()
    preprocess = _read_json(root / "reports/preprocessing_manifest.json")
    split = _read_json(root / "reports/split_manifest.json")
    registry = _read_json(root / "models/phase3/model_registry.json")
    selection = _read_json(root / "reports/phase3/model_selection.json")
    policy = _read_json(root / "reports/phase4/monitoring_policy.json")
    calibration = _read_json(root / "reports/phase4/calibration_manifest.json")
    monitoring_manifest = _read_json(root / "reports/phase4/monitoring_manifest.json")
    if len(registry["models"]) != 12 or len(calibration["thresholds"]) != 8:
        raise ValueError("Expected 12 frozen models and eight plant/bin thresholds")
    if monitoring_manifest["test_partition_parsed_or_evaluated"] is not False:
        raise ValueError("Approved monitoring manifest has unexpected test access")
    models = {
        model_id: {
            key: entry[key]
            for key in (
                "artifact_filename",
                "artifact_sha256",
                "plant_id",
                "model_type",
                "training_objective",
                "feature_names",
                "intercept",
                "coefficients",
                "post_processing_policy",
                "train_date_range",
                "training_feature_ranges",
                "train_row_count",
                "train_dataset_sha256",
            )
        }
        for model_id, entry in sorted(registry["models"].items())
    }
    return {
        "protocol_version": "0.8.0-pre-evaluation-freeze",
        "source_git_commit": SOURCE_COMMIT,
        "evaluation_state": "prepared_unexecuted_reserved_test",
        "prior_partition_access_disclosure": (
            "The existing real-data preprocessing integration test was run during Phase 8 "
            "preparation and parsed raw rows from the reserved calendar period. No held-out "
            "model or monitoring evaluation was run. This is not a clean pre-access freeze."
        ),
        "dataset_sha256": {
            "raw": preprocess["input_dataset_sha256"],
            "processed": preprocess["output_dataset_sha256"],
        },
        "partition_metadata": split,
        "partition_rules": {
            "train_end_exclusive": preprocess["pipeline_configuration"]["train_end_exclusive"],
            "validation_end_exclusive": preprocess["pipeline_configuration"]["val_end_exclusive"],
            "test_start_inclusive": "2020-06-13 00:00:00",
            "test_end_exclusive": "2020-06-18 00:00:00",
            "timestamp_is_naive_plant_clock": True,
            "same_timestamp_stays_in_one_partition": True,
            "no_cross_partition_events_or_intervals": True,
        },
        "model_registry": models,
        "selection_decisions": {
            "source_partition": "validation",
            "selected_by_plant": {
                str(plant["plant_id"]): {
                    "model_id": plant["selected_model_id"],
                    "rationale": plant["rationale"],
                }
                for plant in selection["plants"].values()
            },
            "parsimony_tolerance": selection["parsimony_tolerance"],
            "policy": selection["selection_policy"],
            "operational_reference_excluded_from_primary_selection": selection[
                "operational_reference_excluded_from_primary_selection"
            ],
            "replacement_selection_using_test_forbidden": True,
        },
        "monitoring_policy": policy,
        "frozen_calibration": {
            "source_partition": "train",
            "thresholds": calibration["thresholds"],
            "folds": calibration["folds"],
            "all_eligible_includes_zero_output": calibration["all_eligible_includes_zero_output"],
            "conditional_positive_output_is_diagnostic_only": calibration[
                "conditional_positive_output_is_diagnostic_only"
            ],
            "quantile_method": calibration["quantile_method"],
        },
        "evaluation": {
            "models": "all twelve, separately by plant; raw and clip_zero policies",
            "populations": {
                "all_eligible": "all partition modeling observations for the model's plant",
                "irr_gt_0": "IRRADIATION > 0",
                "irr_ge_0.01": "IRRADIATION >= 0.01",
                "irr_ge_0.05": "IRRADIATION >= 0.05",
                "conditional_active_generation_analysis": (
                    "IRRADIATION >= 0.01 and AC_POWER > 0; secondary, target-conditioned"
                ),
            },
            "metrics": ["sample_count", "mae", "mse", "rmse", "r2", "mean_signed_residual"],
            "metric_conventions": {
                "residual": "actual minus predicted",
                "mse": "mean squared residual, denominator n",
                "r2": "1 - SSE/SST; null when n<2 or SST=0; not percentage accuracy",
                "undefined_or_unavailable": "JSON null; never NaN or Infinity",
            },
            "generalization": {
                "absolute_metric_difference": "test minus validation, same model/policy/population",
                "relative_metric_difference_pct": (
                    "100 * (test - validation) / abs(validation); null when denominator=0"
                ),
                "baseline_relative_improvement_pct": (
                    "100 * (baseline error - model error) / baseline error; "
                    "null when baseline error=0"
                ),
                "descriptive_slices": ["day", "inverter"],
                "dependence": "inverters share weather and timestamps; no row-iid inference",
                "uncertainty_intervals": "none predeclared for five-day test period",
                "favorable_cutoff": None,
            },
        },
        "availability": {
            "classifications": [
                "observed_generation",
                "recorded_zero_generation",
                "missing_plant_generation_timestamp",
                "missing_inverter_generation_observation",
                "missing_weather_observation",
            ],
            "source": "expected 15-minute roster grid and approved Phase 2 anti-join metadata",
            "missing_is_zero": False,
        },
        "energy": {
            "rule": "trapezoid of adjacent eligible positive deficits",
            "duration_minutes": 15,
            "require_both_endpoints_and_nominal_continuity": True,
            "overlap_counted_once_per_inverter_interval": True,
            "no_cross_partition_intervals": True,
            "native_units": "unconfirmed native AC power-unit-hours",
        },
        "financial": {
            "default_mode": "native",
            "watt_conversion_kw_per_native_unit": 0.001,
            "tariffs_and_plant_conversions": "explicit hypothetical assumptions only",
            "combined_requires_compatible_tariff_and_currency": True,
            "annual_extrapolation": False,
        },
        "monitoring_reporting": {
            "statistics": [
                "eligibility",
                "three_signal_counts",
                "unique_affected_observations",
                "multiple_signal_observations",
                "signal_specific_persistent_events",
                "event_duration_and_confirmation",
                "expected_grid_coverage",
                "native_integrated_reference_deficit",
            ],
            "fault_labels_available": False,
            "classification_accuracy_metrics": None,
        },
        "scientific_limitations": [
            "Short dataset and five-day validation and reserved test windows",
            "Correlated inverter observations sharing weather and timestamps",
            "No verified equipment fault labels or fault classification accuracy",
            "Unconfirmed physical AC power units and unverified plant tariffs",
            "Operational-reference target conditioning creates selection bias",
            "Plant 2 historical zero-output masking and residual heteroscedasticity",
            "No established seasonal generalization or future weather forecast",
        ],
        "methodology_artifact_sha256": {name: sha256(root / name) for name in METHODOLOGY_FILES},
        "planned_report_names": list(REPORT_NAMES),
        "planned_figure_names": [
            "validation_vs_test_daytime_rmse.png",
            "test_residual_quantiles.png",
            "test_monitoring_signal_counts.png",
        ],
    }


def serialized_protocol(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def verify_protocol(root: Path) -> tuple[dict[str, Any], str]:
    """Verify frozen bytes, metadata equality and all protected artifact hashes."""
    root = root.resolve()
    path = root / PROTOCOL_PATH
    actual = sha256(path)
    frozen = (root / FINGERPRINT_PATH).read_text(encoding="ascii").strip().upper()
    if actual != frozen:
        raise ValueError("Scientific protocol fingerprint mismatch")
    protocol = _read_json(path)
    if protocol != build_protocol(root):
        raise ValueError("Scientific protocol differs from approved source metadata")
    for group, directory in (("raw", "data/raw"), ("processed", "data/processed")):
        for name, expected in protocol["dataset_sha256"][group].items():
            if sha256(root / directory / name) != expected:
                raise ValueError(f"Dataset fingerprint mismatch: {group}/{name}")
    for model_id, entry in protocol["model_registry"].items():
        if sha256(root / "models/phase3" / entry["artifact_filename"]) != entry["artifact_sha256"]:
            raise ValueError(f"Model fingerprint mismatch: {model_id}")
    for name, expected in protocol["methodology_artifact_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Methodology fingerprint mismatch: {name}")
    return protocol, actual
