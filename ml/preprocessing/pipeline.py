"""End-to-end deterministic preprocessing pipeline for SolarGuard AI Phase 2."""

import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.preprocessing.audit import (
    audit_merge_outer,
    audit_missing_observations,
    audit_structural_quality_and_units,
    build_split_manifest,
    compute_training_statistics,
)
from ml.preprocessing.loader import compute_sha256, load_raw_datasets
from ml.preprocessing.schemas import (
    CONTEXTUAL_COLUMNS,
    DIAGNOSTIC_COLUMNS,
    EXPECTED_CALENDAR_END,
    EXPECTED_CALENDAR_START,
    FORBIDDEN_MODEL_FEATURES,
    MULTIPLE_REGRESSION_FEATURES,
    NOMINAL_INTERVAL_MINUTES,
    PROCESSED_COLUMN_ORDER,
    RAW_FILE_SPECS,
    SIMPLE_REGRESSION_FEATURES,
    TARGET_COLUMN,
    TRAIN_END_EXCLUSIVE,
    VAL_END_EXCLUSIVE,
    DatasetValidationError,
)


def assert_feature_contracts() -> None:
    """Verify regression feature lists contain zero forbidden or target-derived columns."""
    for name, features in (
        ("simple_linear_regression", SIMPLE_REGRESSION_FEATURES),
        ("multiple_linear_regression", MULTIPLE_REGRESSION_FEATURES),
    ):
        overlap = set(features).intersection(FORBIDDEN_MODEL_FEATURES)
        if overlap:
            raise DatasetValidationError(
                f"Feature contract violation in {name}: forbidden columns {sorted(overlap)}"
            )


def merge_plant_generation_and_weather(
    gen_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    plant_label: str,
) -> pd.DataFrame:
    """Merge inverter-level generation with plant-level weather via validated many-to-one join."""
    gen_plants = set(gen_df["PLANT_ID"].unique().tolist())
    wx_plants = set(wx_df["PLANT_ID"].unique().tolist())
    if gen_plants != wx_plants:
        raise DatasetValidationError(
            f"Cross-plant merge prevented for {plant_label}: "
            f"generation PLANT_ID={sorted(gen_plants)} vs weather PLANT_ID={sorted(wx_plants)}"
        )

    if wx_df.duplicated(subset=["PLANT_ID", "DATE_TIME"]).any():
        raise DatasetValidationError(
            f"Weather dataset for {plant_label} has duplicate (PLANT_ID, DATE_TIME) keys"
        )

    gen_prep = gen_df.rename(columns={"SOURCE_KEY": "INVERTER_ID"})
    wx_prep = wx_df.rename(columns={"SOURCE_KEY": "WEATHER_SOURCE_KEY"})

    merged = pd.merge(
        gen_prep,
        wx_prep,
        on=["PLANT_ID", "DATE_TIME"],
        how="inner",
        validate="many_to_one",
    )
    return merged.sort_values(["PLANT_ID", "DATE_TIME", "INVERTER_ID"]).reset_index(drop=True)


def add_diagnostic_and_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-free diagnostic flags, interval continuity metadata, and calendar fields."""
    out = df.sort_values(["PLANT_ID", "INVERTER_ID", "DATE_TIME"]).copy()

    # Compute elapsed minutes within each (PLANT_ID, INVERTER_ID) time series
    elapsed_minutes = (
        out.groupby(["PLANT_ID", "INVERTER_ID"], sort=False)["DATE_TIME"]
        .diff()
        .dt.total_seconds()
        .div(60.0)
    )
    out["INTERVAL_MINUTES"] = elapsed_minutes

    safe_elapsed = elapsed_minutes.fillna(float(NOMINAL_INTERVAL_MINUTES))
    missing_intervals = np.where(
        elapsed_minutes.isna(),
        0,
        np.where(
            safe_elapsed > NOMINAL_INTERVAL_MINUTES,
            np.maximum(0, np.rint(safe_elapsed / NOMINAL_INTERVAL_MINUTES).astype(int) - 1),
            0,
        ),
    )
    out["MISSING_INTERVAL_COUNT"] = missing_intervals.astype("int64")

    out["CONTINUITY_STATUS"] = np.where(
        elapsed_minutes.isna(),
        "initial",
        np.where(
            elapsed_minutes == NOMINAL_INTERVAL_MINUTES,
            "nominal_15min",
            np.where(elapsed_minutes > NOMINAL_INTERVAL_MINUTES, "gap_detected", "irregular"),
        ),
    )

    out["TEMP_DELTA"] = out["MODULE_TEMPERATURE"] - out["AMBIENT_TEMPERATURE"]
    out["IS_DAYTIME"] = out["IRRADIATION"] > 0.0
    out["IS_DAYTIME_ZERO_AC"] = (out["IRRADIATION"] > 0.0) & (out["AC_POWER"] == 0.0)
    out["DC_TO_AC_RATIO"] = np.where(
        out["AC_POWER"] > 0.0,
        out["DC_POWER"] / out["AC_POWER"],
        np.nan,
    )

    out["HOUR"] = out["DATE_TIME"].dt.hour.astype("int64")
    out["MINUTE"] = out["DATE_TIME"].dt.minute.astype("int64")
    out["DAY_OF_WEEK"] = out["DATE_TIME"].dt.day_name()
    out["DATE"] = out["DATE_TIME"].dt.strftime("%Y-%m-%d")

    return out.sort_values(["PLANT_ID", "DATE_TIME", "INVERTER_ID"]).reset_index(drop=True)


def assign_chronological_splits(
    df: pd.DataFrame,
    train_end_exclusive: pd.Timestamp,
    val_end_exclusive: pd.Timestamp,
) -> pd.DataFrame:
    """Assign deterministic chronological train/validation/test partition labels."""
    out = df.copy()
    ts = out["DATE_TIME"]
    out["SPLIT"] = np.where(
        ts < train_end_exclusive,
        "train",
        np.where(ts < val_end_exclusive, "validation", "test"),
    )
    return out


def write_deterministic_csv(df: pd.DataFrame, path: Path) -> str:
    """Sort deterministically, serialize CSV with LF endings, and return its SHA-256 hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = (
        df.sort_values(["PLANT_ID", "DATE_TIME", "INVERTER_ID"])
        .loc[:, list(PROCESSED_COLUMN_ORDER)]
        .copy()
    )
    ordered["DATE_TIME"] = ordered["DATE_TIME"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ordered.to_csv(path, index=False, lineterminator="\n")
    return compute_sha256(path)


def write_deterministic_json(payload: dict[str, Any], path: Path) -> None:
    """Write deterministic formatted JSON with sorted keys and LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized)


def _installed_package_versions() -> dict[str, str]:
    """Collect installed versions of runtime ML and scientific dependencies."""
    packages = ("pandas", "numpy", "scikit-learn", "joblib", "matplotlib", "seaborn")
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def run_preprocessing_pipeline(
    raw_dir: Path,
    processed_dir: Path,
    reports_dir: Path,
    verify_hashes: bool = True,
    calendar_start: str = EXPECTED_CALENDAR_START,
    calendar_end: str = EXPECTED_CALENDAR_END,
    train_end_exclusive: str = TRAIN_END_EXCLUSIVE,
    val_end_exclusive: str = VAL_END_EXCLUSIVE,
) -> dict[str, Any]:
    """Execute full Phase 2 validation, auditing, merging, splitting, and artifact export."""
    assert_feature_contracts()

    raw_datasets = load_raw_datasets(raw_dir=raw_dir, verify_hashes=verify_hashes)
    input_hashes = {
        spec.filename: compute_sha256(raw_dir / spec.filename) for spec in RAW_FILE_SPECS
    }

    p1_gen = raw_datasets["plant_1_generation"]
    p1_wx = raw_datasets["plant_1_weather"]
    p2_gen = raw_datasets["plant_2_generation"]
    p2_wx = raw_datasets["plant_2_weather"]

    cal_start_ts = pd.Timestamp(calendar_start)
    cal_end_ts = pd.Timestamp(calendar_end)
    train_end_ts = pd.Timestamp(train_end_exclusive)
    val_end_ts = pd.Timestamp(val_end_exclusive)

    # Outer merge audits (captures both left-only generation and right-only weather timestamps)
    p1_merge_audit = audit_merge_outer(p1_gen, p1_wx, plant_label="Plant 1")
    p2_merge_audit = audit_merge_outer(p2_gen, p2_wx, plant_label="Plant 2")

    # Missing observation & temporal completeness audits
    p1_missing = audit_missing_observations(
        p1_gen, p1_wx, cal_start_ts, cal_end_ts, plant_label="Plant 1"
    )
    p2_missing = audit_missing_observations(
        p2_gen, p2_wx, cal_start_ts, cal_end_ts, plant_label="Plant 2"
    )

    # Structural quality & empirical unit ratio audits
    p1_quality = audit_structural_quality_and_units(p1_gen, p1_wx, plant_label="Plant 1")
    p2_quality = audit_structural_quality_and_units(p2_gen, p2_wx, plant_label="Plant 2")

    # Inner joins for validated modeling datasets
    p1_merged = assign_chronological_splits(
        add_diagnostic_and_temporal_features(
            merge_plant_generation_and_weather(p1_gen, p1_wx, plant_label="Plant 1")
        ),
        train_end_exclusive=train_end_ts,
        val_end_exclusive=val_end_ts,
    )
    p2_merged = assign_chronological_splits(
        add_diagnostic_and_temporal_features(
            merge_plant_generation_and_weather(p2_gen, p2_wx, plant_label="Plant 2")
        ),
        train_end_exclusive=train_end_ts,
        val_end_exclusive=val_end_ts,
    )

    merged_all = (
        pd.concat([p1_merged, p2_merged], ignore_index=True)
        .sort_values(["PLANT_ID", "DATE_TIME", "INVERTER_ID"])
        .reset_index(drop=True)
    )

    train_df = merged_all.loc[merged_all["SPLIT"] == "train"].reset_index(drop=True)
    val_df = merged_all.loc[merged_all["SPLIT"] == "validation"].reset_index(drop=True)
    test_df = merged_all.loc[merged_all["SPLIT"] == "test"].reset_index(drop=True)

    # Export deterministic CSV datasets
    output_paths = {
        "plant_1_merged.csv": (processed_dir / "plant_1_merged.csv", p1_merged),
        "plant_2_merged.csv": (processed_dir / "plant_2_merged.csv", p2_merged),
        "solar_merged_all.csv": (processed_dir / "solar_merged_all.csv", merged_all),
        "train.csv": (processed_dir / "train.csv", train_df),
        "validation.csv": (processed_dir / "validation.csv", val_df),
        "test.csv": (processed_dir / "test.csv", test_df),
    }
    output_hashes = {
        name: write_deterministic_csv(frame, path) for name, (path, frame) in output_paths.items()
    }

    # Build reports
    merge_audit_report = {
        "overall": {
            "total_raw_generation_rows": int(p1_gen.shape[0] + p2_gen.shape[0]),
            "total_raw_weather_rows": int(p1_wx.shape[0] + p2_wx.shape[0]),
            "total_matched_modeling_rows": int(merged_all.shape[0]),
            "total_unmatched_generation_rows": int(
                p1_merge_audit["unmatched_generation_rows"]
                + p2_merge_audit["unmatched_generation_rows"]
            ),
            "total_weather_only_timestamps": int(
                p1_merge_audit["weather_only_timestamps"]
                + p2_merge_audit["weather_only_timestamps"]
            ),
            "many_to_one_validated": True,
        },
        "plants": {
            "plant_1": p1_merge_audit,
            "plant_2": p2_merge_audit,
        },
    }

    split_manifest = build_split_manifest(
        merged_all=merged_all,
        train_end_exclusive=train_end_ts,
        val_end_exclusive=val_end_ts,
    )

    training_stats = compute_training_statistics(train_df)

    data_quality_report = {
        "raw_record_counts": {
            "plant_1_generation": int(p1_gen.shape[0]),
            "plant_1_weather": int(p1_wx.shape[0]),
            "plant_2_generation": int(p2_gen.shape[0]),
            "plant_2_weather": int(p2_wx.shape[0]),
            "total_raw_records": int(
                p1_gen.shape[0] + p1_wx.shape[0] + p2_gen.shape[0] + p2_wx.shape[0]
            ),
        },
        "structural_quality_and_units": {
            "plant_1": p1_quality,
            "plant_2": p2_quality,
        },
        "missing_observation_analysis": {
            "plant_1": p1_missing,
            "plant_2": p2_missing,
        },
        "training_partition_eda_statistics": training_stats,
        "temporal_gap_summary": {
            label: {
                "initial": int((frame["CONTINUITY_STATUS"] == "initial").sum()),
                "nominal_15min": int((frame["CONTINUITY_STATUS"] == "nominal_15min").sum()),
                "gap_detected": int((frame["CONTINUITY_STATUS"] == "gap_detected").sum()),
                "irregular": int((frame["CONTINUITY_STATUS"] == "irregular").sum()),
            }
            for label, frame in (("plant_1", p1_merged), ("plant_2", p2_merged))
        },
    }

    preprocessing_manifest = {
        "phase": "phase_2_preprocessing_and_eda",
        "input_dataset_sha256": input_hashes,
        "output_dataset_sha256": output_hashes,
        "pipeline_configuration": {
            "nominal_interval_minutes": NOMINAL_INTERVAL_MINUTES,
            "calendar_start": calendar_start,
            "calendar_end": calendar_end,
            "train_end_exclusive": train_end_exclusive,
            "val_end_exclusive": val_end_exclusive,
            "merge_keys": ["PLANT_ID", "DATE_TIME"],
            "merge_cardinality": "many_to_one",
            "imputation_applied": False,
            "unit_rescaling_applied": False,
            "daytime_zero_ac_rows_preserved": True,
        },
        "transformation_counts": {
            "raw_generation_rows": int(p1_gen.shape[0] + p2_gen.shape[0]),
            "raw_weather_rows": int(p1_wx.shape[0] + p2_wx.shape[0]),
            "merged_modeling_rows": int(merged_all.shape[0]),
            "excluded_unmatched_generation_rows": int(
                p1_merge_audit["unmatched_generation_rows"]
                + p2_merge_audit["unmatched_generation_rows"]
            ),
            "unused_weather_only_timestamps": int(
                p1_merge_audit["weather_only_timestamps"]
                + p2_merge_audit["weather_only_timestamps"]
            ),
            "train_rows": int(train_df.shape[0]),
            "validation_rows": int(val_df.shape[0]),
            "test_rows": int(test_df.shape[0]),
        },
        "exclusion_reasons": {
            "unmatched_generation_without_weather": (
                "Excluded from inner-joined modeling table because contemporaneous weather "
                "inputs are absent and synthetic weather imputation is disallowed."
            ),
            "weather_only_timestamps_without_generation": (
                "No inverter AC_POWER target records exist at these plant timestamps."
            ),
        },
        "feature_definitions": {
            "target": TARGET_COLUMN,
            "simple_linear_regression_features": list(SIMPLE_REGRESSION_FEATURES),
            "multiple_linear_regression_features": list(MULTIPLE_REGRESSION_FEATURES),
            "diagnostic_columns": list(DIAGNOSTIC_COLUMNS),
            "contextual_columns": list(CONTEXTUAL_COLUMNS),
            "forbidden_model_features": sorted(FORBIDDEN_MODEL_FEATURES),
        },
        "dependency_versions": _installed_package_versions(),
    }

    write_deterministic_json(merge_audit_report, reports_dir / "merge_audit.json")
    write_deterministic_json(split_manifest, reports_dir / "split_manifest.json")
    write_deterministic_json(data_quality_report, reports_dir / "phase2_data_quality_audit.json")
    write_deterministic_json(preprocessing_manifest, reports_dir / "preprocessing_manifest.json")

    return {
        "merge_audit": merge_audit_report,
        "split_manifest": split_manifest,
        "data_quality_audit": data_quality_report,
        "preprocessing_manifest": preprocessing_manifest,
    }
