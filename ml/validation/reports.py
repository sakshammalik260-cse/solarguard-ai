"""Frozen-model evaluation and Phase 8 report generation; no fitting or calibration."""

import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.analytics.energy import integrate_deficits
from ml.analytics.financial import build_plant_financial_scenarios
from ml.evaluation.metrics import apply_prediction_policy, compute_regression_metrics
from ml.inference.predictor import SolarPowerPredictor
from ml.monitoring.availability import analyze_availability
from ml.monitoring.calibration import BinThreshold
from ml.monitoring.config import MODEL_IDS, SIGNALS, MonitoringPolicy
from ml.monitoring.events import detect_events
from ml.monitoring.performance import evaluate_observations
from ml.training.model_registry import sanitize_for_strict_json, write_strict_json
from ml.validation.protocol import REPORT_NAMES, sha256

POPULATIONS = (
    "all_eligible",
    "irr_gt_0",
    "irr_ge_0.01",
    "irr_ge_0.05",
    "conditional_active_generation_analysis",
)
METRICS = ("mae", "mse", "rmse", "r2", "mean_signed_residual")
COMPARISON_COLUMNS = (
    "plant_id",
    "model_id",
    "policy",
    "population",
    "sample_count",
    "test_mae",
    "test_mse",
    "test_rmse",
    "test_r2",
    "test_mean_signed_residual",
    "validation_mae",
    "validation_mse",
    "validation_rmse",
    "validation_r2",
    "validation_mean_signed_residual",
    "rmse_change_test_minus_validation",
    "rmse_relative_change_pct",
    "mean_baseline_rmse_improvement_pct",
)
REQUIRED_REPORT_FIELDS = {
    "phase8_model_metrics.json": {"source_partition", "models", "populations"},
    "phase8_generalization_analysis.json": {"source_partitions", "models", "conventions"},
    "phase8_residual_analysis.json": {"source_partition", "models"},
    "phase8_monitoring_summary.json": {"source_partition", "policy_version", "signals", "events"},
    "phase8_availability_summary.json": {"window_start", "window_end_exclusive", "plants"},
    "phase8_energy_summary.json": {
        "possible_inverter_intervals",
        "covered_inverter_intervals",
        "native_by_plant",
    },
    "phase8_financial_scenarios.json": {
        "source_partition",
        "scenario_assumptions_are_hypothetical",
        "scenarios",
    },
}


def validate_partition_frame(frame: pd.DataFrame, partition: str, protocol: dict[str, Any]) -> None:
    """Reject wrong split, boundary crossing, duplicate keys and invalid modeling values."""
    if partition not in ("train", "validation", "test"):
        raise ValueError("Unsupported partition")
    required = {
        "DATE_TIME",
        "PLANT_ID",
        "INVERTER_ID",
        "IRRADIATION",
        "AC_POWER",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "SPLIT",
        "CONTINUITY_STATUS",
    }
    if frame.empty or not required <= set(frame.columns):
        raise ValueError("Partition schema is missing required modeling columns or rows")
    if set(frame["SPLIT"].astype(str)) != {partition}:
        raise ValueError("Partition label mismatch")
    if frame["DATE_TIME"].isna().any() or frame["DATE_TIME"].dt.tz is not None:
        raise ValueError("Partition timestamps must be naive plant-clock values")
    bounds = protocol["partition_rules"]
    if partition == "train":
        left, right = "2020-05-15 00:00:00", bounds["train_end_exclusive"]
    elif partition == "validation":
        left, right = bounds["train_end_exclusive"], bounds["validation_end_exclusive"]
    else:
        left, right = bounds["test_start_inclusive"], bounds["test_end_exclusive"]
    if frame["DATE_TIME"].min() < pd.Timestamp(left) or frame["DATE_TIME"].max() >= pd.Timestamp(
        right
    ):
        raise ValueError("Partition timestamps cross frozen boundaries")
    if frame.duplicated(["PLANT_ID", "INVERTER_ID", "DATE_TIME"]).any():
        raise ValueError("Duplicate plant/inverter/timestamp observations")
    if not set(frame["PLANT_ID"].unique()) <= {4135001, 4136001}:
        raise ValueError("Unknown plant in evaluation partition")
    for column in ("IRRADIATION", "AC_POWER", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"):
        if not np.isfinite(pd.to_numeric(frame[column], errors="coerce")).all():
            raise ValueError(f"Non-finite modeling column {column}")
    expected = protocol["partition_metadata"]["partitions"][partition]["rows"]
    if len(frame) != expected:
        raise ValueError("Partition row count differs from frozen split metadata")


def load_frozen_models(root: Path, protocol: dict[str, Any]) -> dict[str, SolarPowerPredictor]:
    """Deserialize only byte-verified local artifacts and cross-check internal metadata."""
    result = {}
    for model_id, frozen in protocol["model_registry"].items():
        path = root / "models/phase3" / frozen["artifact_filename"]
        if sha256(path) != frozen["artifact_sha256"]:
            raise ValueError(f"Model fingerprint mismatch: {model_id}")
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or not {"estimator", "metadata"} <= set(bundle):
            raise ValueError(f"Malformed frozen model bundle: {model_id}")
        metadata = bundle["metadata"]
        for key in (
            "model_id",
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
        ):
            if metadata.get(key) != (model_id if key == "model_id" else frozen[key]):
                raise ValueError(f"Model metadata mismatch: {model_id}.{key}")
        result[model_id] = SolarPowerPredictor(bundle["estimator"], metadata)
    return result


def _masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    irradiation = frame["IRRADIATION"].to_numpy(dtype=float)
    actual = frame["AC_POWER"].to_numpy(dtype=float)
    return {
        "all_eligible": np.ones(len(frame), dtype=bool),
        "irr_gt_0": irradiation > 0,
        "irr_ge_0.01": irradiation >= 0.01,
        "irr_ge_0.05": irradiation >= 0.05,
        "conditional_active_generation_analysis": (irradiation >= 0.01) & (actual > 0),
    }


def model_metrics(
    frame: pd.DataFrame, models: dict[str, SolarPowerPredictor]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exactly the published Phase 3 populations under raw and clip-zero policies."""
    results: dict[str, Any] = {}
    residuals: dict[str, Any] = {}
    for model_id, predictor in sorted(models.items()):
        entry = predictor.metadata
        plant = frame.loc[frame["PLANT_ID"] == entry["plant_id"]]
        features = entry["feature_names"] or ["IRRADIATION"]
        x = plant[features].to_numpy(dtype=float)
        y = plant["AC_POWER"].to_numpy(dtype=float)
        raw = np.asarray(predictor.estimator.predict(x), dtype=float)
        if raw.shape != y.shape or not np.isfinite(raw).all():
            raise ValueError(f"Invalid frozen prediction shape or value: {model_id}")
        masks = _masks(plant)
        policies = {}
        for name in ("raw", "clip_zero"):
            prediction = apply_prediction_policy(raw, name)
            policies[name] = {
                population: compute_regression_metrics(y[mask], prediction[mask])
                for population, mask in masks.items()
            }
        applied_residual = y - np.maximum(0.0, raw)
        residuals[model_id] = {
            "plant_id": entry["plant_id"],
            "policy": "clip_zero",
            "sample_count": len(y),
            "zero_output_count": int((y == 0).sum()),
            "mean": float(np.mean(applied_residual)),
            "median": float(np.median(applied_residual)),
            "p05": float(np.quantile(applied_residual, 0.05)),
            "p95": float(np.quantile(applied_residual, 0.95)),
            "per_day": {},
            "per_inverter": {},
        }
        for label, values in (
            ("per_day", plant["DATE_TIME"].dt.strftime("%Y-%m-%d")),
            ("per_inverter", plant["INVERTER_ID"]),
        ):
            for key in sorted(values.unique()):
                mask = (values == key).to_numpy()
                residuals[model_id][label][str(key)] = compute_regression_metrics(
                    y[mask], np.maximum(0.0, raw[mask])
                )
        results[model_id] = {
            "plant_id": entry["plant_id"],
            "training_objective": entry["training_objective"],
            "features": entry["feature_names"],
            "policies": policies,
            "feature_domain_coverage": {
                "eligible_rows": int(
                    np.logical_and.reduce(
                        [
                            plant[feature].between(bounds["min"], bounds["max"]).to_numpy()
                            for feature, bounds in entry["training_feature_ranges"].items()
                        ]
                    ).sum()
                )
                if entry["training_feature_ranges"]
                else len(plant),
                "total_rows": len(plant),
            },
        }
    return results, residuals


def _relative_change(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or previous == 0:
        return None
    return 100.0 * (current - previous) / abs(previous)


def comparison_and_generalization(
    test_metrics: dict[str, Any],
    training_metrics: dict[str, Any],
    validation_metrics: dict[str, Any],
    test_residuals: dict[str, Any],
    protocol: dict[str, Any],
    root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply predeclared comparisons; no post-test selection or favorable cutoff."""
    registry = json.loads((root / "models/phase3/model_registry.json").read_text(encoding="utf-8"))
    published_residuals = json.loads(
        (root / "reports/phase3/residual_summary.json").read_text(encoding="utf-8")
    )["models"]
    rows = []
    generalization: dict[str, Any] = {}
    for model_id, result in sorted(test_metrics.items()):
        entry = registry["models"][model_id]
        plant_id = result["plant_id"]
        plant_number = 1 if plant_id == 4135001 else 2
        baseline_id = f"B{plant_number}_plant_{plant_number}_mean_baseline"
        generalization[model_id] = {
            "plant_id": plant_id,
            "training": training_metrics[model_id],
            "validation": entry["validation_metrics"],
            "test": result,
            "metric_differences_test_minus_validation": {},
            "descriptive_shift": {
                "zero_output_share_pct": {
                    "validation": entry["validation_metrics"]["clip_zero"]["all_eligible"][
                        "zero_power_share_pct"
                    ],
                    "test": result["policies"]["clip_zero"]["all_eligible"]["zero_power_share_pct"],
                },
                "feature_domain_coverage": {
                    "validation": validation_metrics[model_id]["feature_domain_coverage"],
                    "test": result["feature_domain_coverage"],
                },
                "signed_residual_distribution": {
                    "validation": published_residuals[model_id]["overall_distribution"],
                    "test": {
                        key: test_residuals[model_id][key]
                        for key in ("sample_count", "mean", "median", "p05", "p95")
                    },
                },
            },
        }
        for policy in ("raw", "clip_zero"):
            for population in POPULATIONS:
                current = result["policies"][policy][population]
                previous = entry["validation_metrics"][policy][population]
                baseline = test_metrics[baseline_id]["policies"][policy][population]
                difference = {
                    metric: {
                        "absolute": current[metric] - previous[metric]
                        if current[metric] is not None and previous[metric] is not None
                        else None,
                        "relative_pct": _relative_change(current[metric], previous[metric]),
                    }
                    for metric in METRICS
                }
                generalization[model_id]["metric_differences_test_minus_validation"][
                    f"{policy}/{population}"
                ] = difference
                row = {
                    "plant_id": plant_id,
                    "model_id": model_id,
                    "policy": policy,
                    "population": population,
                    "sample_count": current["sample_count"],
                    "rmse_change_test_minus_validation": difference["rmse"]["absolute"],
                    "rmse_relative_change_pct": difference["rmse"]["relative_pct"],
                    "mean_baseline_rmse_improvement_pct": (
                        100.0 * (baseline["rmse"] - current["rmse"]) / baseline["rmse"]
                        if baseline["rmse"] not in (None, 0) and current["rmse"] is not None
                        else None
                    ),
                }
                for metric in METRICS:
                    row[f"test_{metric}"] = current[metric]
                    row[f"validation_{metric}"] = previous[metric]
                rows.append(row)
    return rows, generalization


def monitoring_reports(
    frame: pd.DataFrame,
    models: dict[str, SolarPowerPredictor],
    protocol: dict[str, Any],
    root: Path,
    partition: str = "test",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Reuse approved thresholds and event/interval rules without recalibration."""
    if partition not in ("validation", "test"):
        raise ValueError("Monitoring reports require validation or approved test partition")
    frozen = protocol["frozen_calibration"]
    thresholds = {
        (item["plant_id"], item["bin_name"]): BinThreshold(**item) for item in frozen["thresholds"]
    }
    policy_values = {
        key: value
        for key, value in protocol["monitoring_policy"].items()
        if key in MonitoringPolicy.__dataclass_fields__
    }
    policy = MonitoringPolicy(**policy_values)
    selected = {
        plant_id: (models[observed], models[reference])
        for plant_id, (observed, reference) in MODEL_IDS.items()
    }
    bounds = protocol["partition_rules"]
    start = pd.Timestamp(
        bounds["validation_end_exclusive"] if partition == "test" else bounds["train_end_exclusive"]
    )
    end = pd.Timestamp(
        bounds["test_end_exclusive"] if partition == "test" else bounds["validation_end_exclusive"]
    )
    roster_frame = pd.read_csv(
        root / "data/processed/train.csv", usecols=["PLANT_ID", "INVERTER_ID"]
    )
    roster = {
        int(pid): sorted(group["INVERTER_ID"].unique().tolist())
        for pid, group in roster_frame.groupby("PLANT_ID")
    }
    observations, events = detect_events(
        evaluate_observations(frame, selected, thresholds, policy), policy
    )
    ledger, energy = integrate_deficits(observations, start, end, roster=roster)
    availability = analyze_availability(
        frame, roster, start, end, root / "reports/merge_audit.json"
    )
    signal_total = observations[list(SIGNALS)].sum(axis=1)
    event_rows = []
    if not events.empty:
        for row in events.itertuples(index=False):
            event_rows.append(
                {
                    "signal_type": row.signal_type,
                    "duration_minutes": row.elapsed_duration_minutes,
                    "confirmation_timestamp": row.confirmation_timestamp.isoformat(),
                    "start_timestamp": row.start_timestamp.isoformat(),
                }
            )
    monitoring = {
        "source_partition": partition,
        "policy_version": policy.policy_version,
        "observation_count": len(observations),
        "monitoring_eligible_count": int(observations["monitoring_eligible"].sum()),
        "signals": {name: int(observations[name].sum()) for name in SIGNALS},
        "unique_affected_observations": int((signal_total >= 1).sum()),
        "multiple_signal_observations": int((signal_total >= 2).sum()),
        "persistent_signal_specific_event_count": len(events),
        "events": event_rows,
        "fault_classification_accuracy": None,
        "interpretation": "potential underperformance only; no verified fault labels",
    }
    native_by_plant = {}
    for pid in sorted(roster):
        covered = ledger.loc[(ledger["PLANT_ID"] == pid) & (ledger["coverage_status"] == "covered")]
        native_by_plant[pid] = (
            float(covered["native_deficit_power_unit_hours"].sum()) if len(covered) else None
        )
    energy["native_by_plant"] = native_by_plant
    financial = {
        "source_partition": partition,
        "scenario_assumptions_are_hypothetical": True,
        "scenarios": build_plant_financial_scenarios(native_by_plant),
    }
    return monitoring, availability, energy, financial


def write_reports(
    output_dir: Path,
    payloads: dict[str, dict[str, Any]],
    comparison: list[dict[str, Any]],
    protocol_sha256: str,
    source_commit: str,
) -> dict[str, Any]:
    """Write strict results once to a new, isolated Phase 8 directory."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Phase 8 output directory already contains files")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        if name not in REQUIRED_REPORT_FIELDS:
            raise ValueError(f"Unapproved report name: {name}")
        if not isinstance(payload, dict) or not REQUIRED_REPORT_FIELDS[name] <= set(payload):
            raise ValueError(f"Incomplete Phase 8 report schema: {name}")
        write_strict_json(payload, output_dir / name)
    with (output_dir / "phase8_model_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)
    expected = set(REPORT_NAMES) - {"phase8_evaluation_manifest.json"}
    if set(path.name for path in output_dir.iterdir() if path.is_file()) != expected:
        raise ValueError("Phase 8 report inventory is incomplete")
    figure_hashes = generate_figures(output_dir / "figures", payloads, comparison)
    manifest = {
        "source_git_commit": source_commit,
        "scientific_protocol_sha256": protocol_sha256,
        "evaluation_partition": "test",
        "methodology_frozen_before_heldout_model_evaluation": True,
        "prior_partition_access_disclosure": (
            "A pre-existing preprocessing integration test parsed raw reserved-period rows "
            "during Phase 8 preparation; see the reviewed scientific protocol."
        ),
        "generated_file_sha256": {
            path.name: sha256(path) for path in sorted(output_dir.iterdir()) if path.is_file()
        },
        "figure_file_sha256": figure_hashes,
    }
    write_strict_json(manifest, output_dir / "phase8_evaluation_manifest.json")
    return sanitize_for_strict_json(manifest)


def generate_figures(
    directory: Path, payloads: dict[str, dict[str, Any]], comparison: list[dict[str, Any]]
) -> dict[str, str]:
    """Draw descriptive figures from computed results after the test gate opens."""
    from matplotlib import pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    selections = [
        row
        for row in comparison
        if row["model_id"].startswith(("M1_", "M3_"))
        and row["policy"] == "clip_zero"
        and row["population"] == "irr_ge_0.01"
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(selections))
    ax.bar(
        positions - 0.18,
        [row["validation_rmse"] for row in selections],
        0.36,
        label="Published validation",
    )
    ax.bar(
        positions + 0.18,
        [row["test_rmse"] for row in selections],
        0.36,
        label="Held-out test",
    )
    ax.set_xticks(positions, [row["model_id"].split("_")[0] for row in selections])
    ax.set_ylabel("Daytime RMSE, dataset-native AC power")
    ax.set_title("Frozen selected regressions: validation versus test")
    ax.legend()
    fig.tight_layout()
    first = directory / "validation_vs_test_daytime_rmse.png"
    fig.savefig(first, dpi=150)
    plt.close(fig)

    residuals = payloads["phase8_residual_analysis.json"]["models"]
    selected = [(name, item) for name, item in residuals.items() if name.startswith(("M1_", "M3_"))]
    fig, ax = plt.subplots(figsize=(8, 4))
    for index, (_, item) in enumerate(selected):
        ax.plot([index, index], [item["p05"], item["p95"]], linewidth=4)
        ax.scatter([index], [item["median"]], color="black", zorder=3)
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xticks(range(len(selected)), [name.split("_")[0] for name, _ in selected])
    ax.set_ylabel("Signed residual, native AC power")
    ax.set_title("Held-out residual median and 5th–95th percentiles")
    fig.tight_layout()
    second = directory / "test_residual_quantiles.png"
    fig.savefig(second, dpi=150)
    plt.close(fig)

    signals = payloads["phase8_monitoring_summary.json"]["signals"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(signals), list(signals.values()))
    ax.set_ylabel("Flagged test observations")
    ax.set_title("Frozen provisional monitoring signals; categories may overlap")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    third = directory / "test_monitoring_signal_counts.png"
    fig.savefig(third, dpi=150)
    plt.close(fig)
    return {path.name: sha256(path) for path in (first, second, third)}
