"""Validated dataset loading and strict test-partition isolation for Phase 3."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.preprocessing.loader import compute_sha256
from ml.preprocessing.schemas import (
    FORBIDDEN_MODEL_FEATURES,
    MULTIPLE_REGRESSION_FEATURES,
    SIMPLE_REGRESSION_FEATURES,
    TARGET_COLUMN,
)
from ml.training.config import (
    OPERATIONAL_REF_MIN_IRRADIATION,
    ModelTrainingError,
    PartitionIsolationError,
)

FORBIDDEN_PHASE3_FILENAMES: frozenset[str] = frozenset(
    {
        "test.csv",
        "solar_merged_all.csv",
        "plant_1_merged.csv",
        "plant_2_merged.csv",
        "Plant_1_Generation_Data.csv",
        "Plant_1_Weather_Sensor_Data.csv",
        "Plant_2_Generation_Data.csv",
        "Plant_2_Weather_Sensor_Data.csv",
    }
)

REQUIRED_PHASE3_COLUMNS: tuple[str, ...] = (
    "DATE_TIME",
    "PLANT_ID",
    "INVERTER_ID",
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "AC_POWER",
    "SPLIT",
)


def assert_allowed_regression_features(feature_names: tuple[str, ...] | list[str]) -> None:
    """Ensure feature names match approved regression allowlists and contain no leakage."""
    ordered = tuple(feature_names)
    if ordered not in (SIMPLE_REGRESSION_FEATURES, MULTIPLE_REGRESSION_FEATURES):
        raise ModelTrainingError(
            f"Unapproved regression feature set {ordered}. "
            f"Allowed: {SIMPLE_REGRESSION_FEATURES} or {MULTIPLE_REGRESSION_FEATURES}"
        )
    overlap = set(ordered).intersection(FORBIDDEN_MODEL_FEATURES)
    if overlap:
        raise ModelTrainingError(
            f"Forbidden target/diagnostic features detected: {sorted(overlap)}"
        )


def verify_processed_manifest_hashes(
    processed_dir: Path,
    manifest_path: Path,
) -> dict[str, str]:
    """Verify SHA-256 hashes of all processed CSVs without parsing test.csv content."""
    if not manifest_path.is_file():
        raise ModelTrainingError(f"Missing Phase 2 preprocessing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hashes: dict[str, str] = manifest.get("output_dataset_sha256", {})
    if not expected_hashes:
        raise ModelTrainingError("Phase 2 manifest contains no output_dataset_sha256 entries")

    verified: dict[str, str] = {}
    for filename, expected in expected_hashes.items():
        file_path = processed_dir / filename
        if not file_path.is_file():
            raise ModelTrainingError(f"Missing processed dataset file: {file_path}")
        actual = compute_sha256(file_path)
        if actual != expected:
            raise ModelTrainingError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
            )
        verified[filename] = actual
    return verified


def assert_path_not_test_or_merged(path: Path) -> None:
    """Reject paths pointing to reserved test, merged, or raw datasets."""
    if path.name in FORBIDDEN_PHASE3_FILENAMES:
        raise PartitionIsolationError(
            f"Phase 3 partition isolation forbids loading '{path.name}'. "
            "Use train.csv or validation.csv only."
        )


def _load_partition_csv(path: Path, expected_split: str) -> pd.DataFrame:
    """Load a processed partition CSV and enforce strict schema and split isolation."""
    assert_path_not_test_or_merged(path)
    if not path.is_file():
        raise ModelTrainingError(f"Partition CSV not found: {path}")

    df = pd.read_csv(path, parse_dates=["DATE_TIME"])
    missing_cols = [col for col in REQUIRED_PHASE3_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ModelTrainingError(f"{path.name} missing required Phase 3 columns: {missing_cols}")
    if df.empty:
        raise ModelTrainingError(f"{path.name} contains zero rows")

    observed_splits = set(df["SPLIT"].dropna().astype(str).unique().tolist())
    if "test" in observed_splits:
        raise PartitionIsolationError(
            f"Reserved test partition rows detected inside {path.name}; access forbidden in Phase 3"
        )
    if observed_splits != {expected_split}:
        raise ModelTrainingError(
            f"{path.name} expected SPLIT={{'{expected_split}'}}, found {sorted(observed_splits)}"
        )

    numeric_check_cols = (*MULTIPLE_REGRESSION_FEATURES, TARGET_COLUMN)
    for col in numeric_check_cols:
        if df[col].isna().any():
            raise ModelTrainingError(f"{path.name} contains missing values in {col}")
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ModelTrainingError(f"{path.name} contains non-finite values in {col}")

    return df.sort_values(["PLANT_ID", "DATE_TIME", "INVERTER_ID"]).reset_index(drop=True)


def load_training_dataset(path: Path) -> pd.DataFrame:
    """Load and validate train.csv exclusively."""
    return _load_partition_csv(path, expected_split="train")


def load_validation_dataset(path: Path) -> pd.DataFrame:
    """Load and validate validation.csv exclusively."""
    return _load_partition_csv(path, expected_split="validation")


def filter_operational_reference_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Return active-generation subset (IRRADIATION >= 0.01 and AC_POWER > 0)."""
    mask = (df["IRRADIATION"] >= OPERATIONAL_REF_MIN_IRRADIATION) & (df[TARGET_COLUMN] > 0.0)
    return df.loc[mask].copy().reset_index(drop=True)
