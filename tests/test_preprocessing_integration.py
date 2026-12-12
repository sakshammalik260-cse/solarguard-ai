"""Integration tests against local Kaggle raw CSVs (skipped if raw files are absent)."""

from pathlib import Path

import pandas as pd
import pytest

from ml.preprocessing.pipeline import run_preprocessing_pipeline
from ml.preprocessing.schemas import RAW_FILE_SPECS

RAW_DIR = Path("data/raw")
RAW_FILES_PRESENT = all((RAW_DIR / spec.filename).is_file() for spec in RAW_FILE_SPECS)

pytestmark = pytest.mark.skipif(
    not RAW_FILES_PRESENT,
    reason="Original Kaggle raw CSV files are not present in data/raw/",
)


def test_real_dataset_pipeline_counts_and_reproducibility(tmp_path: Path) -> None:
    """Run pipeline twice on real data and verify exact counts, splits, and SHA-256 equality."""
    run1_proc = tmp_path / "run1_processed"
    run1_rep = tmp_path / "run1_reports"
    run2_proc = tmp_path / "run2_processed"
    run2_rep = tmp_path / "run2_reports"

    res1 = run_preprocessing_pipeline(RAW_DIR, run1_proc, run1_rep, verify_hashes=True)
    res2 = run_preprocessing_pipeline(RAW_DIR, run2_proc, run2_rep, verify_hashes=True)

    merge_overall = res1["merge_audit"]["overall"]
    assert merge_overall["total_matched_modeling_rows"] == 136472
    assert merge_overall["total_unmatched_generation_rows"] == 4
    assert merge_overall["total_weather_only_timestamps"] == 25

    splits = res1["split_manifest"]["partitions"]
    assert splits["train"]["rows"] == 94276
    assert splits["validation"]["rows"] == 21120
    assert splits["test"]["rows"] == 21076
    assert res1["split_manifest"]["timestamp_overlap_checks"]["zero_timestamp_leakage_verified"]

    # Deterministic output hashes across independent runs
    assert (
        res1["preprocessing_manifest"]["output_dataset_sha256"]
        == res2["preprocessing_manifest"]["output_dataset_sha256"]
    )

    # Confirm daytime zero-AC rows preserved (1,553 Plant 1 + 6,700 Plant 2 across full merged)
    merged = pd.read_csv(run1_proc / "solar_merged_all.csv")
    assert int(merged["IS_DAYTIME_ZERO_AC"].sum()) == 8253
