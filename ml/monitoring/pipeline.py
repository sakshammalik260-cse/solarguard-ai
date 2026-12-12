"""Validation-only Phase 4 orchestration and deterministic artifact export."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.analytics.aggregation import aggregate_results
from ml.analytics.energy import integrate_deficits
from ml.analytics.financial import FinancialScenario, build_plant_financial_scenarios
from ml.inference.predictor import SolarPowerPredictor
from ml.monitoring.availability import analyze_availability, build_availability_grid
from ml.monitoring.calibration import calibrate_thresholds, fold_scores
from ml.monitoring.config import MODEL_IDS, REFERENCE_ALTERNATIVES, MonitoringPolicy
from ml.monitoring.events import detect_events
from ml.monitoring.performance import evaluate_observations
from ml.preprocessing.loader import compute_sha256, verify_raw_checksums
from ml.training.datasets import (
    load_training_dataset,
    load_validation_dataset,
    verify_processed_manifest_hashes,
)
from ml.training.model_registry import read_model_registry, write_strict_json


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    for col in output.columns:
        if output[col].dtype == "object":
            output[col] = output[col].map(
                lambda value: (
                    json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                )
            )
    output.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def _signal_counts(frame: pd.DataFrame, events: pd.DataFrame) -> dict[str, Any]:
    eligible = int((frame["eligibility_reason"] == "eligible").sum())
    signal_columns = ["statistical_deviation", "reference_gap", "zero_output"]
    signals_per_observation = frame[signal_columns].sum(axis=1)
    return {
        "observation_count": len(frame),
        "eligible_count": eligible,
        "eligible_share_pct": 100.0 * eligible / len(frame) if len(frame) else None,
        "statistical_deviation_count": int(frame["statistical_deviation"].sum()),
        "reference_gap_count": int(frame["reference_gap"].sum()),
        "zero_output_count": int(frame["zero_output"].sum()),
        "unique_observations_with_any_signal": int((signals_per_observation >= 1).sum()),
        "observations_with_multiple_signals": int((signals_per_observation >= 2).sum()),
        "persistent_event_count": len(events),
        "persistent_events_by_signal": {
            signal: int((events["signal_type"] == signal).sum()) if not events.empty else 0
            for signal in ("statistical_deviation", "reference_gap", "zero_output")
        },
        "eligibility_reasons": {
            str(k): int(v) for k, v in frame["eligibility_reason"].value_counts().items()
        },
        "reference_gap_distribution_pct": {
            "median": float(frame["relative_reference_gap_pct"].median()),
            "p90": float(frame["relative_reference_gap_pct"].quantile(0.90)),
            "p95": float(frame["relative_reference_gap_pct"].quantile(0.95)),
        },
    }


def _high_bin_diagnostics(scores: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for plant_id in MODEL_IDS:
        eligible = scores.loc[(scores["PLANT_ID"] == plant_id) & scores["ELIGIBLE"]]
        result[str(plant_id)] = {}
        for label, low, high in (("0.20_to_0.50", 0.20, 0.50), ("0.50_plus", 0.50, np.inf)):
            subset = eligible.loc[eligible["IRRADIATION"].between(low, high, inclusive="left")]
            residual = subset["REFERENCE_RESIDUAL"].to_numpy(dtype=float)
            med = float(np.median(residual)) if len(residual) else None
            result[str(plant_id)][label] = {
                "observations": len(subset),
                "median_residual": med,
                "mad_residual": float(np.median(np.abs(residual - med)))
                if med is not None
                else None,
            }
    return result


def run_phase4_monitoring(
    root: Path = Path("."),
    output_dir: Path = Path("reports/phase4"),
    policy: MonitoringPolicy | None = None,
    window_start: str = "2020-06-08 00:00:00",
    window_end_exclusive: str = "2020-06-13 00:00:00",
    plant_scenarios: dict[int, FinancialScenario] | None = None,
    illustrative_tariffs: bool = False,
    create_figures: bool = True,
) -> dict[str, Any]:
    """Generate Phase 4 reports without loading reserved test feature or target rows."""
    root = root.resolve()
    output_dir = output_dir.resolve()
    policy = policy or MonitoringPolicy()
    start, end = pd.Timestamp(window_start), pd.Timestamp(window_end_exclusive)
    if start < pd.Timestamp("2020-06-08") or end > pd.Timestamp("2020-06-13") or end <= start:
        raise ValueError("Phase 4 development analysis is restricted to the validation window")
    if start != start.floor("15min") or end != end.floor("15min"):
        raise ValueError("Analysis boundaries must align to 15-minute slots")
    raw_hashes = verify_raw_checksums(root / "data/raw")
    processed_hashes = verify_processed_manifest_hashes(
        root / "data/processed", root / "reports/preprocessing_manifest.json"
    )
    train = load_training_dataset(root / "data/processed/train.csv")
    validation = load_validation_dataset(root / "data/processed/validation.csv")
    validation = validation.loc[
        (validation["DATE_TIME"] >= start) & (validation["DATE_TIME"] < end)
    ].copy()
    if validation.empty:
        raise ValueError("No validation observations in requested window")
    registry_path = root / "models/phase3/model_registry.json"
    registry = read_model_registry(registry_path)
    if registry.get("model_count") != 12 or len(registry.get("models", {})) != 12:
        raise ValueError("Expected 12 registered production models")
    for entry in registry["models"].values():
        if (
            compute_sha256(root / "models/phase3" / entry["artifact_filename"])
            != entry["artifact_sha256"]
        ):
            raise ValueError(f"Model artifact checksum mismatch: {entry['model_id']}")
    predictors = {
        plant_id: (
            SolarPowerPredictor.from_registry(observed_id, root / "models/phase3", plant_id),
            SolarPowerPredictor.from_registry(reference_id, root / "models/phase3", plant_id),
        )
        for plant_id, (observed_id, reference_id) in MODEL_IDS.items()
    }
    scores, folds = fold_scores(train)
    thresholds, threshold_details = calibrate_thresholds(scores, policy)
    roster = {
        int(plant_id): sorted(group["INVERTER_ID"].unique().tolist())
        for plant_id, group in train.groupby("PLANT_ID")
    }
    availability = analyze_availability(
        validation, roster, start, end, root / "reports/merge_audit.json"
    )
    availability_grid = build_availability_grid(
        validation, roster, start, end, root / "reports/merge_audit.json"
    )
    base = evaluate_observations(validation, predictors, thresholds, policy)
    observations, events = detect_events(base, policy)
    availability_grid = availability_grid.drop(columns="monitoring_status").merge(
        observations[["DATE_TIME", "PLANT_ID", "INVERTER_ID", "status"]],
        on=["DATE_TIME", "PLANT_ID", "INVERTER_ID"],
        how="left",
        validate="one_to_one",
    )
    availability_grid = availability_grid.rename(columns={"status": "monitoring_status"})
    availability_grid["monitoring_status"] = availability_grid["monitoring_status"].fillna(
        "missing_data"
    )
    ledger, energy = integrate_deficits(observations, start, end, roster=roster)
    inverter_summary, plant_summary = aggregate_results(
        observations, events, ledger, roster, availability
    )
    plant_summary["overall"] = _signal_counts(observations, events)
    plant_summary["window_start"] = str(start)
    plant_summary["window_end_exclusive"] = str(end)

    # One-factor-at-a-time comparisons retain the declared provisional default.
    cutoff_sensitivity: dict[str, Any] = {}
    for cutoff in (0.01, 0.05, 0.10, 0.20):
        candidate = replace(policy, irradiation_cutoff=cutoff)
        obs, ev = detect_events(
            evaluate_observations(validation, predictors, thresholds, candidate), candidate
        )
        cutoff_sensitivity[str(cutoff)] = _signal_counts(obs, ev)
    quantile_sensitivity: dict[str, Any] = {}
    for quantile in (0.025, 0.05, 0.10):
        candidate = replace(policy, lower_tail_quantile=quantile)
        candidate_thresholds, _ = calibrate_thresholds(scores, candidate)
        obs, ev = detect_events(
            evaluate_observations(validation, predictors, candidate_thresholds, candidate),
            candidate,
        )
        quantile_sensitivity[str(quantile)] = _signal_counts(obs, ev)
    conditional_thresholds = {
        key: replace(value, residual_threshold=value.conditional_threshold)
        for key, value in thresholds.items()
    }
    conditional_observations, conditional_events = detect_events(
        evaluate_observations(validation, predictors, conditional_thresholds, policy), policy
    )
    conditional_sensitivity = {
        "population_used_to_calibrate": "positive_actual_power_only",
        "diagnostic_not_default_policy": True,
        "validation_results_on_all_eligible_rows": _signal_counts(
            conditional_observations, conditional_events
        ),
    }
    persistence_sensitivity: dict[str, Any] = {}
    for minimum in (2, 3, 4):
        candidate = replace(policy, persistence_observations=minimum)
        _, ev = detect_events(base, candidate)
        persistence_sensitivity[str(minimum)] = {
            "persistent_event_count": len(ev),
            "by_signal": {
                signal: int((ev["signal_type"] == signal).sum()) if not ev.empty else 0
                for signal in ("statistical_deviation", "reference_gap", "zero_output")
            },
        }
    financial = build_plant_financial_scenarios(
        {pid: plant_summary["plants"][str(pid)]["native_power_unit_hours"] for pid in MODEL_IDS},
        scenarios=plant_scenarios,
        illustrative_tariffs=illustrative_tariffs,
    )
    calibration = {
        "source_partition": "train",
        "folds": folds,
        "thresholds": threshold_details,
        "high_irradiation_diagnostics": _high_bin_diagnostics(scores),
        "quantile_method": "numpy linear interpolation; strict residual < threshold",
        "all_eligible_includes_zero_output": True,
        "conditional_positive_output_is_diagnostic_only": True,
        "temporary_estimators_replace_production_artifacts": False,
    }
    phase3_metrics = json.loads(
        (root / "reports/phase3/model_metrics.json").read_text(encoding="utf-8")
    )["models"]
    reference_sensitivity = {}
    for plant_id, (_, selected_id) in MODEL_IDS.items():
        reference_sensitivity[str(plant_id)] = {}
        for model_id in (selected_id, REFERENCE_ALTERNATIVES[plant_id]):
            metrics = phase3_metrics[model_id]["policies"]["clip_zero"]
            reference_sensitivity[str(plant_id)][model_id] = {
                "all_eligible": metrics["all_eligible"],
                "irradiation_ge_0_01": metrics["irr_ge_0.01"],
                "conditional_active_generation": metrics["conditional_active_generation_analysis"],
                "source": "existing Phase 3 validation metrics",
            }
    plant_native = sum(
        item["native_power_unit_hours"] or 0.0 for item in plant_summary["plants"].values()
    )
    if energy["total_native_power_unit_hours"] is not None and not np.isclose(
        plant_native, energy["total_native_power_unit_hours"], rtol=1e-12
    ):
        raise ValueError("Plant and interval-ledger native deficit totals do not reconcile")
    if (
        sum(item["covered_inverter_intervals"] for item in plant_summary["plants"].values())
        != (energy["covered_inverter_intervals"])
    ):
        raise ValueError("Plant and interval-ledger coverage counts do not reconcile")
    energy["aggregation_reconciled"] = True
    policy_report = {
        **policy.as_dict(),
        "model_routing": {str(k): list(v) for k, v in MODEL_IDS.items()},
        "irradiation_bins": [
            list(item)
            for item in (
                (0.01, 0.05, "b01_05"),
                (0.05, 0.10, "b05_10"),
                (0.10, 0.20, "b10_20"),
                (0.20, None, "b20_plus"),
            )
        ],
        "absolute_floor_formula": (
            "0.05 * median positive reference prediction in scored training bin"
        ),
        "denominator_floor_formula": "max(1e-9, 0.01 * median positive reference prediction)",
        "statistical_flag_rule": (
            "reference residual < lower-tail quantile AND deficit >= absolute floor "
            "AND relative gap >= 10%"
        ),
        "quantile_interpolation": "linear",
        "initial_policy_is_provisional": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_outputs = {
        "calibration_manifest.json": calibration,
        "monitoring_policy.json": policy_report,
        "plant_summary.json": plant_summary,
        "availability_summary.json": availability,
        "threshold_sensitivity.json": {
            "irradiation_cutoff": cutoff_sensitivity,
            "quantile": quantile_sensitivity,
            "conditional_positive_output_calibration": conditional_sensitivity,
        },
        "reference_model_sensitivity.json": reference_sensitivity,
        "persistence_sensitivity.json": persistence_sensitivity,
        "energy_deficit_summary.json": energy,
        "financial_scenarios.json": {"scenarios": financial, "tariffs_are_hypothetical": True},
    }
    for name, payload in json_outputs.items():
        write_strict_json(payload, output_dir / name)
    csv_outputs = {
        "monitoring_observations.csv": observations,
        "availability_grid.csv": availability_grid,
        "potential_underperformance_events.csv": events,
        "inverter_summary.csv": inverter_summary,
        "energy_interval_ledger.csv": ledger,
    }
    for name, frame in csv_outputs.items():
        _write_csv(frame, output_dir / name)
    figure_names: list[str] = []
    if create_figures:
        from ml.monitoring.visualizations import generate_figures

        figure_names = generate_figures(
            observations,
            events,
            ledger,
            scores,
            threshold_details,
            availability,
            cutoff_sensitivity,
            quantile_sensitivity,
            persistence_sensitivity,
            financial,
            output_dir / "figures",
        )
    manifest = {
        "phase": "phase_4_validation_monitoring",
        "policy_version": policy.policy_version,
        "analysis_partition": "validation",
        "test_partition_parsed_or_evaluated": False,
        "window_start": str(start),
        "window_end_exclusive": str(end),
        "raw_dataset_sha256": raw_hashes,
        "processed_dataset_sha256": processed_hashes,
        "model_artifact_sha256": {k: v["artifact_sha256"] for k, v in registry["models"].items()},
        "generated_file_sha256": {
            name: compute_sha256(output_dir / name)
            for name in sorted([*json_outputs, *csv_outputs])
        },
        "figure_names": figure_names,
    }
    write_strict_json(manifest, output_dir / "monitoring_manifest.json")
    return {
        "calibration": calibration,
        "observations": observations,
        "events": events,
        "availability": availability,
        "energy": energy,
        "financial": financial,
        "plant_summary": plant_summary,
        "manifest": manifest,
    }
