"""Reproducible Phase 3 model training orchestration."""

import importlib.metadata
import platform
from pathlib import Path
from typing import Any

import pandas as pd

from ml.preprocessing.loader import compute_sha256, verify_raw_checksums
from ml.preprocessing.schemas import RAW_FILE_SPECS, TARGET_COLUMN
from ml.training.baselines import ConstantPowerBaseline
from ml.training.config import (
    DEFAULT_PREDICTION_POLICY,
    MODEL_SPECS,
    MODEL_VERSION,
    PLANT_IDS,
    PLANT_LABELS,
    ModelSpec,
    ModelTrainingError,
)
from ml.training.datasets import (
    filter_operational_reference_subset,
    load_training_dataset,
    verify_processed_manifest_hashes,
)
from ml.training.linear_models import (
    compute_multicollinearity_diagnostics,
    fit_ols_linear_regression,
)
from ml.training.model_registry import (
    save_model_artifact,
    write_model_registry,
    write_strict_json,
)


def _installed_versions() -> dict[str, str]:
    """Return runtime versions of training and serialization dependencies."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in ("scikit-learn", "pandas", "numpy", "joblib", "matplotlib", "seaborn"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _fit_spec(
    spec: ModelSpec,
    plant_train_df: pd.DataFrame,
    train_dataset_sha256: str,
    dependency_versions: dict[str, str],
) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
    """Fit one ModelSpec strictly on plant_train_df and return estimator + metadata."""
    if spec.training_objective == "operational_reference":
        subset = filter_operational_reference_subset(plant_train_df)
    else:
        subset = plant_train_df

    if subset.empty:
        raise ModelTrainingError(f"Empty training population for {spec.model_id}")

    train_date_range = {
        "start": subset["DATE_TIME"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "end": subset["DATE_TIME"].max().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if spec.model_type in ("baseline_mean", "baseline_zero"):
        strategy = "mean" if spec.model_type == "baseline_mean" else "zero"
        estimator = ConstantPowerBaseline(strategy=strategy)
        x_dummy = subset.loc[:, ["IRRADIATION"]].to_numpy(dtype=float)
        y_train = subset[TARGET_COLUMN].to_numpy(dtype=float)
        estimator.fit(x_dummy, y_train)
        intercept = float(estimator.constant_value_ or 0.0)
        coefficients: dict[str, float] = {}
        equation = f"{TARGET_COLUMN} = {intercept:.6f}"
        feature_ranges: dict[str, dict[str, float]] = {}
        residual_stats = {
            "count": int(y_train.shape[0]),
            "mean": float((y_train - intercept).mean()),
        }
        ols_extra = None
    else:
        fit_info = fit_ols_linear_regression(subset, spec.feature_names, TARGET_COLUMN)
        estimator = fit_info["estimator"]
        intercept = fit_info["intercept"]
        coefficients = fit_info["coefficients"]
        equation = fit_info["equation"]
        feature_ranges = fit_info["training_feature_ranges"]
        residual_stats = fit_info["training_residual_stats"]
        ols_extra = {
            "standardized_coefficients": fit_info["standardized_coefficients"],
            "training_residual_stats": residual_stats,
        }

    metadata: dict[str, Any] = {
        "model_id": spec.model_id,
        "plant_id": spec.plant_id,
        "plant_label": PLANT_LABELS[spec.plant_id],
        "model_type": spec.model_type,
        "training_objective": spec.training_objective,
        "feature_names": list(spec.feature_names),
        "target_name": TARGET_COLUMN,
        "coefficients": coefficients,
        "intercept": intercept,
        "equation": equation,
        "train_date_range": train_date_range,
        "train_row_count": int(subset.shape[0]),
        "train_zero_ac_count": int((subset[TARGET_COLUMN] == 0.0).sum()),
        "train_dataset_sha256": train_dataset_sha256,
        "dependency_versions": dependency_versions,
        "training_feature_ranges": feature_ranges,
        "training_residual_stats": residual_stats,
        "post_processing_policy": (
            DEFAULT_PREDICTION_POLICY
            if spec.training_objective == "observed_generation"
            else "raw"
        ),
        "artifact_filename": spec.artifact_filename,
        "model_version": MODEL_VERSION,
        "description": spec.description,
        "validation_metrics": None,
    }
    return estimator, metadata, ols_extra


def run_phase3_training(
    processed_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models/phase3"),
    reports_dir: Path = Path("reports/phase3"),
    raw_dir: Path = Path("data/raw"),
    phase2_manifest_path: Path = Path("reports/preprocessing_manifest.json"),
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Fit all 12 Phase 3 predictors, serialize Joblib bundles, and write manifests."""
    if verify_hashes:
        raw_hashes = verify_raw_checksums(raw_dir, RAW_FILE_SPECS)
        processed_hashes = verify_processed_manifest_hashes(processed_dir, phase2_manifest_path)
    else:
        raw_hashes = {}
        processed_hashes = {}

    train_path = processed_dir / "train.csv"
    train_sha256 = compute_sha256(train_path)
    train_df = load_training_dataset(train_path)

    dependency_versions = _installed_versions()
    registry_entries: dict[str, dict[str, Any]] = {}
    coeff_rows: list[dict[str, Any]] = []
    equations_report: dict[str, Any] = {}

    for spec in MODEL_SPECS:
        plant_train = train_df.loc[train_df["PLANT_ID"] == spec.plant_id].reset_index(drop=True)
        estimator, metadata, ols_extra = _fit_spec(
            spec=spec,
            plant_train_df=plant_train,
            train_dataset_sha256=train_sha256,
            dependency_versions=dependency_versions,
        )

        artifact_path = models_dir / spec.artifact_filename
        artifact_sha256 = save_model_artifact(estimator, metadata, artifact_path)
        metadata["artifact_sha256"] = artifact_sha256
        registry_entries[spec.model_id] = metadata

        equations_report[spec.model_id] = {
            "plant_id": spec.plant_id,
            "model_type": spec.model_type,
            "training_objective": spec.training_objective,
            "train_row_count": metadata["train_row_count"],
            "intercept": metadata["intercept"],
            "coefficients": metadata["coefficients"],
            "equation": metadata["equation"],
            "standardized_coefficients": (
                ols_extra["standardized_coefficients"] if ols_extra else {}
            ),
        }

        if spec.feature_names:
            for feat in spec.feature_names:
                coeff_rows.append(
                    {
                        "model_id": spec.model_id,
                        "plant_id": spec.plant_id,
                        "model_type": spec.model_type,
                        "training_objective": spec.training_objective,
                        "train_row_count": metadata["train_row_count"],
                        "intercept": metadata["intercept"],
                        "feature_name": feat,
                        "coefficient": metadata["coefficients"][feat],
                        "standardized_coefficient": (
                            ols_extra["standardized_coefficients"][feat] if ols_extra else None
                        ),
                    }
                )
        else:
            coeff_rows.append(
                {
                    "model_id": spec.model_id,
                    "plant_id": spec.plant_id,
                    "model_type": spec.model_type,
                    "training_objective": spec.training_objective,
                    "train_row_count": metadata["train_row_count"],
                    "intercept": metadata["intercept"],
                    "feature_name": "(constant_only)",
                    "coefficient": 0.0,
                    "standardized_coefficient": None,
                }
            )

    multicollinearity = {
        f"plant_{pid}": compute_multicollinearity_diagnostics(
            train_df.loc[train_df["PLANT_ID"] == pid].reset_index(drop=True)
        )
        for pid in PLANT_IDS
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    write_model_registry(registry_entries, models_dir / "model_registry.json")
    write_strict_json(equations_report, reports_dir / "model_equations.json")
    write_strict_json(multicollinearity, reports_dir / "multicollinearity_diagnostics.json")

    coeff_df = pd.DataFrame(coeff_rows).sort_values(["model_id", "feature_name"])
    coeff_df.to_csv(reports_dir / "regression_coefficients.csv", index=False, lineterminator="\n")

    training_manifest = {
        "phase": "phase_3_model_training",
        "model_version": MODEL_VERSION,
        "test_partition_accessed": False,
        "raw_dataset_sha256": raw_hashes,
        "processed_dataset_sha256": processed_hashes,
        "train_dataset_sha256": train_sha256,
        "training_populations": {
            f"plant_{pid}": {
                "observed_generation_rows": int((train_df["PLANT_ID"] == pid).sum()),
                "operational_reference_rows": int(
                    filter_operational_reference_subset(
                        train_df.loc[train_df["PLANT_ID"] == pid]
                    ).shape[0]
                ),
            }
            for pid in PLANT_IDS
        },
        "trained_model_ids": [spec.model_id for spec in MODEL_SPECS],
        "artifact_sha256": {
            mid: entry["artifact_sha256"] for mid, entry in registry_entries.items()
        },
        "dependency_versions": dependency_versions,
    }
    write_strict_json(training_manifest, reports_dir / "training_manifest.json")

    return {
        "training_manifest": training_manifest,
        "registry": registry_entries,
        "equations": equations_report,
        "multicollinearity": multicollinearity,
    }
