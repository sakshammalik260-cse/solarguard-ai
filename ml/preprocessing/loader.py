"""Read-only CSV loading, checksum verification, and strict schema validation."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ml.preprocessing.schemas import (
    RAW_FILE_SPECS,
    DatasetValidationError,
    RawFileSpec,
)


def compute_sha256(path: Path) -> str:
    """Return uppercase hexadecimal SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_raw_checksums(
    raw_dir: Path,
    specs: tuple[RawFileSpec, ...] = RAW_FILE_SPECS,
) -> dict[str, str]:
    """Verify all raw CSV files exist and match documented SHA-256 checksums."""
    verified: dict[str, str] = {}
    for spec in specs:
        file_path = raw_dir / spec.filename
        if not file_path.is_file():
            raise DatasetValidationError(f"Missing required raw dataset file: {file_path}")
        actual = compute_sha256(file_path)
        if actual != spec.expected_sha256:
            raise DatasetValidationError(
                f"SHA-256 mismatch for {spec.filename}: "
                f"expected {spec.expected_sha256}, got {actual}"
            )
        verified[spec.filename] = actual
    return verified


def load_and_validate_csv(
    path: Path,
    expected_columns: tuple[str, ...],
    numeric_columns: tuple[str, ...],
    timestamp_format: str,
    expected_plant_id: int | None = None,
    key_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Load a CSV read-only and validate columns, numerics, timestamps, and keys."""
    if not path.is_file():
        raise DatasetValidationError(f"Dataset file does not exist: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(f"{path.name} missing required columns: {missing_cols}")

    if df.empty:
        raise DatasetValidationError(f"{path.name} contains zero data rows")

    # Validate non-empty string identifiers
    for text_col in ("DATE_TIME", "SOURCE_KEY"):
        if df[text_col].isna().any() or (df[text_col].str.strip() == "").any():
            raise DatasetValidationError(f"{path.name} has missing or blank values in {text_col}")

    # Validate strict numeric parsing and disallow NaN or +/-inf
    for col in numeric_columns:
        if df[col].isna().any():
            raise DatasetValidationError(f"{path.name} contains missing values in {col}")
        parsed_num = pd.to_numeric(df[col], errors="coerce")
        if parsed_num.isna().any():
            raise DatasetValidationError(
                f"{path.name} contains malformed non-numeric values in {col}"
            )
        if not np.isfinite(parsed_num.to_numpy(dtype=float)).all():
            raise DatasetValidationError(
                f"{path.name} contains non-finite (inf/-inf) values in {col}"
            )
        df[col] = parsed_num

    df["PLANT_ID"] = df["PLANT_ID"].astype("int64")
    if expected_plant_id is not None:
        observed_plants = sorted(df["PLANT_ID"].unique().tolist())
        if observed_plants != [expected_plant_id]:
            raise DatasetValidationError(
                f"{path.name} expected PLANT_ID={expected_plant_id}, found {observed_plants}"
            )

    # Parse timestamps strictly with explicit format
    try:
        parsed_ts = pd.to_datetime(df["DATE_TIME"], format=timestamp_format, errors="raise")
    except (ValueError, TypeError) as exc:
        raise DatasetValidationError(
            f"{path.name} failed strict timestamp parsing with format '{timestamp_format}': {exc}"
        ) from exc

    if parsed_ts.isna().any():
        raise DatasetValidationError(f"{path.name} contains NaT timestamps after parsing")
    df["DATE_TIME"] = parsed_ts

    # Check exact row duplicates and composite primary key duplicates
    exact_dups = int(df.duplicated().sum())
    if exact_dups > 0:
        raise DatasetValidationError(f"{path.name} contains {exact_dups} exact duplicate rows")

    if key_columns:
        key_dups = int(df.duplicated(subset=list(key_columns)).sum())
        if key_dups > 0:
            raise DatasetValidationError(
                f"{path.name} contains {key_dups} duplicate keys for {key_columns}"
            )

    return df.loc[:, list(expected_columns)].copy()


def load_raw_datasets(raw_dir: Path, verify_hashes: bool = True) -> dict[str, pd.DataFrame]:
    """Load and validate all four raw CSV datasets without modifying source files."""
    if verify_hashes:
        verify_raw_checksums(raw_dir)

    datasets: dict[str, pd.DataFrame] = {}
    for spec in RAW_FILE_SPECS:
        datasets[spec.key] = load_and_validate_csv(
            path=raw_dir / spec.filename,
            expected_columns=spec.expected_columns,
            numeric_columns=spec.numeric_columns,
            timestamp_format=spec.timestamp_format,
            expected_plant_id=spec.plant_id,
            key_columns=spec.key_columns,
        )
    return datasets
