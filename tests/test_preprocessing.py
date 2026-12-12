"""Fast, fixture-based unit tests for SolarGuard AI Phase 2 preprocessing."""

from pathlib import Path

import pandas as pd
import pytest

from ml.preprocessing.audit import audit_merge_outer, build_split_manifest
from ml.preprocessing.loader import compute_sha256, load_and_validate_csv
from ml.preprocessing.pipeline import (
    add_diagnostic_and_temporal_features,
    assert_feature_contracts,
    assign_chronological_splits,
    merge_plant_generation_and_weather,
    write_deterministic_csv,
)
from ml.preprocessing.schemas import (
    FORBIDDEN_MODEL_FEATURES,
    GENERATION_COLUMNS,
    GENERATION_NUMERIC_COLUMNS,
    MULTIPLE_REGRESSION_FEATURES,
    SIMPLE_REGRESSION_FEATURES,
    TARGET_COLUMN,
    WEATHER_COLUMNS,
    WEATHER_NUMERIC_COLUMNS,
    DatasetValidationError,
)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    df = pd.DataFrame(rows, columns=header)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def _sample_generation_df(plant_id: int = 4135001) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "DATE_TIME": pd.Timestamp("2020-05-15 08:00:00"),
                "PLANT_ID": plant_id,
                "SOURCE_KEY": "INV_B",
                "DC_POWER": 1000.0,
                "AC_POWER": 100.0,
                "DAILY_YIELD": 50.0,
                "TOTAL_YIELD": 10000.0,
            },
            {
                "DATE_TIME": pd.Timestamp("2020-05-15 08:00:00"),
                "PLANT_ID": plant_id,
                "SOURCE_KEY": "INV_A",
                "DC_POWER": 0.0,
                "AC_POWER": 0.0,
                "DAILY_YIELD": 0.0,
                "TOTAL_YIELD": 9000.0,
            },
            # Missing 08:15 slot -> 30-min elapsed interval (1 missing interval)
            {
                "DATE_TIME": pd.Timestamp("2020-05-15 08:30:00"),
                "PLANT_ID": plant_id,
                "SOURCE_KEY": "INV_A",
                "DC_POWER": 2000.0,
                "AC_POWER": 200.0,
                "DAILY_YIELD": 75.0,
                "TOTAL_YIELD": 9025.0,
            },
        ]
    )


def _sample_weather_df(plant_id: int = 4135001) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "DATE_TIME": pd.Timestamp("2020-05-15 08:00:00"),
                "PLANT_ID": plant_id,
                "SOURCE_KEY": "WX_1",
                "AMBIENT_TEMPERATURE": 25.0,
                "MODULE_TEMPERATURE": 35.0,
                "IRRADIATION": 0.45,
            },
            {
                "DATE_TIME": pd.Timestamp("2020-05-15 08:15:00"),
                "PLANT_ID": plant_id,
                "SOURCE_KEY": "WX_1",
                "AMBIENT_TEMPERATURE": 25.5,
                "MODULE_TEMPERATURE": 36.0,
                "IRRADIATION": 0.50,
            },
            {
                "DATE_TIME": pd.Timestamp("2020-05-15 08:30:00"),
                "PLANT_ID": plant_id,
                "SOURCE_KEY": "WX_1",
                "AMBIENT_TEMPERATURE": 26.0,
                "MODULE_TEMPERATURE": 37.0,
                "IRRADIATION": 0.60,
            },
        ]
    )


def test_missing_required_columns_raises(tmp_path: Path) -> None:
    """Missing required schema columns must fail validation loudly."""
    csv_path = _write_csv(
        tmp_path / "missing_col.csv",
        ["DATE_TIME", "PLANT_ID", "SOURCE_KEY", "DC_POWER", "AC_POWER", "DAILY_YIELD"],
        [["15-05-2020 00:00", 4135001, "INV_1", 0, 0, 0]],
    )
    with pytest.raises(DatasetValidationError, match="missing required columns"):
        load_and_validate_csv(
            path=csv_path,
            expected_columns=GENERATION_COLUMNS,
            numeric_columns=GENERATION_NUMERIC_COLUMNS,
            timestamp_format="%d-%m-%Y %H:%M",
        )


def test_malformed_numeric_values_raises(tmp_path: Path) -> None:
    """Non-numeric values inside numeric columns must fail validation."""
    csv_path = _write_csv(
        tmp_path / "bad_num.csv",
        list(GENERATION_COLUMNS),
        [["15-05-2020 00:00", 4135001, "INV_1", "not_a_number", 0, 0, 100]],
    )
    with pytest.raises(DatasetValidationError, match="malformed non-numeric"):
        load_and_validate_csv(
            path=csv_path,
            expected_columns=GENERATION_COLUMNS,
            numeric_columns=GENERATION_NUMERIC_COLUMNS,
            timestamp_format="%d-%m-%Y %H:%M",
        )


@pytest.mark.parametrize("bad_value", ["inf", "-inf", "Infinity"])
def test_infinite_numeric_values_raises(tmp_path: Path, bad_value: str) -> None:
    """Infinite numeric values must be rejected."""
    csv_path = _write_csv(
        tmp_path / "inf_num.csv",
        list(WEATHER_COLUMNS),
        [["2020-05-15 00:00:00", 4135001, "WX_1", 25.0, 24.0, bad_value]],
    )
    with pytest.raises(DatasetValidationError, match="non-finite"):
        load_and_validate_csv(
            path=csv_path,
            expected_columns=WEATHER_COLUMNS,
            numeric_columns=WEATHER_NUMERIC_COLUMNS,
            timestamp_format="%Y-%m-%d %H:%M:%S",
        )


def test_invalid_timestamps_raises(tmp_path: Path) -> None:
    """Wrong timestamp format or invalid calendar strings must raise."""
    csv_path = _write_csv(
        tmp_path / "bad_ts.csv",
        list(GENERATION_COLUMNS),
        [["2020-05-15 00:00:00", 4135001, "INV_1", 0, 0, 0, 100]],
    )
    with pytest.raises(DatasetValidationError, match="strict timestamp parsing"):
        load_and_validate_csv(
            path=csv_path,
            expected_columns=GENERATION_COLUMNS,
            numeric_columns=GENERATION_NUMERIC_COLUMNS,
            timestamp_format="%d-%m-%Y %H:%M",
        )


def test_duplicate_generation_keys_raises(tmp_path: Path) -> None:
    """Duplicate (PLANT_ID, SOURCE_KEY, DATE_TIME) rows must fail validation."""
    csv_path = _write_csv(
        tmp_path / "dup_gen.csv",
        list(GENERATION_COLUMNS),
        [
            ["15-05-2020 00:00", 4135001, "INV_1", 0, 0, 0, 100],
            ["15-05-2020 00:00", 4135001, "INV_1", 10, 9, 1, 101],
        ],
    )
    with pytest.raises(DatasetValidationError, match="duplicate keys"):
        load_and_validate_csv(
            path=csv_path,
            expected_columns=GENERATION_COLUMNS,
            numeric_columns=GENERATION_NUMERIC_COLUMNS,
            timestamp_format="%d-%m-%Y %H:%M",
            key_columns=("PLANT_ID", "SOURCE_KEY", "DATE_TIME"),
        )


def test_duplicate_weather_keys_raises(tmp_path: Path) -> None:
    """Duplicate (PLANT_ID, DATE_TIME) rows in weather data must fail validation."""
    csv_path = _write_csv(
        tmp_path / "dup_wx.csv",
        list(WEATHER_COLUMNS),
        [
            ["2020-05-15 00:00:00", 4135001, "WX_1", 25.0, 24.0, 0.0],
            ["2020-05-15 00:00:00", 4135001, "WX_2", 25.1, 24.1, 0.0],
        ],
    )
    with pytest.raises(DatasetValidationError, match="duplicate keys"):
        load_and_validate_csv(
            path=csv_path,
            expected_columns=WEATHER_COLUMNS,
            numeric_columns=WEATHER_NUMERIC_COLUMNS,
            timestamp_format="%Y-%m-%d %H:%M:%S",
            key_columns=("PLANT_ID", "DATE_TIME"),
        )


def test_cross_plant_merge_prevention() -> None:
    """Merging Plant 1 generation against Plant 2 weather must fail cleanly."""
    gen = _sample_generation_df(plant_id=4135001)
    wx = _sample_weather_df(plant_id=4136001)

    with pytest.raises(DatasetValidationError, match="Cross-plant merge prevented"):
        merge_plant_generation_and_weather(gen, wx, plant_label="Mismatch")

    with pytest.raises(DatasetValidationError, match="Cross-plant merge prevented"):
        audit_merge_outer(gen, wx, plant_label="Mismatch")


def test_weather_only_timestamp_detection() -> None:
    """Outer merge audit must detect right-only weather timestamps and unmatched gen rows."""
    gen = _sample_generation_df()
    # Add an unmatched generation timestamp
    unmatched = pd.DataFrame(
        [
            {
                "DATE_TIME": pd.Timestamp("2020-05-15 09:00:00"),
                "PLANT_ID": 4135001,
                "SOURCE_KEY": "INV_A",
                "DC_POWER": 500.0,
                "AC_POWER": 50.0,
                "DAILY_YIELD": 80.0,
                "TOTAL_YIELD": 9050.0,
            }
        ]
    )
    gen_with_unmatched = pd.concat([gen, unmatched], ignore_index=True)
    wx = _sample_weather_df()  # 08:15 has no generation row -> weather-only!

    report = audit_merge_outer(gen_with_unmatched, wx, plant_label="Fixture")
    assert report["matched_generation_rows"] == 3
    assert report["unmatched_generation_rows"] == 1
    assert report["weather_only_timestamps"] == 1
    assert report["excluded_weather_only_timestamps"] == ["2020-05-15 08:15:00"]
    assert report["excluded_generation_observations"][0]["DATE_TIME"] == "2020-05-15 09:00:00"


def test_missing_interval_detection_and_zero_power_and_scale_preservation() -> None:
    """Verify gap detection, daytime zero-AC preservation, and unscaled DC/AC preservation."""
    gen = _sample_generation_df()
    wx = _sample_weather_df()

    merged = merge_plant_generation_and_weather(gen, wx, plant_label="Fixture")
    enriched = add_diagnostic_and_temporal_features(merged)

    # Check INV_A gap from 08:00 -> 08:30 (30 min = 1 missing 15-min interval)
    inv_a = enriched.loc[enriched["INVERTER_ID"] == "INV_A"].sort_values("DATE_TIME")
    assert inv_a["CONTINUITY_STATUS"].tolist() == ["initial", "gap_detected"]
    assert inv_a["MISSING_INTERVAL_COUNT"].tolist() == [0, 1]
    assert inv_a["INTERVAL_MINUTES"].iloc[1] == pytest.approx(30.0)

    # Zero-power observation under IRRADIATION > 0 is preserved and flagged
    zero_row = inv_a.iloc[0]
    assert zero_row["IRRADIATION"] == pytest.approx(0.45)
    assert zero_row["AC_POWER"] == 0.0
    assert bool(zero_row["IS_DAYTIME_ZERO_AC"]) is True

    # Original measurement scales (e.g., 10x DC_POWER in Plant 1) remain unscaled
    inv_b = enriched.loc[enriched["INVERTER_ID"] == "INV_B"].iloc[0]
    assert inv_b["DC_POWER"] == pytest.approx(1000.0)
    assert inv_b["AC_POWER"] == pytest.approx(100.0)
    assert inv_b["DC_TO_AC_RATIO"] == pytest.approx(10.0)


def test_chronological_split_isolation() -> None:
    """Timestamps must stay strictly ordered and grouped with zero overlap across splits."""
    gen = pd.DataFrame(
        [
            {
                "DATE_TIME": pd.Timestamp(ts),
                "PLANT_ID": 4135001,
                "SOURCE_KEY": inv,
                "DC_POWER": 100.0,
                "AC_POWER": 98.0,
                "DAILY_YIELD": 10.0,
                "TOTAL_YIELD": 1000.0,
            }
            for ts in ("2020-06-07 23:45:00", "2020-06-08 00:00:00", "2020-06-13 00:00:00")
            for inv in ("INV_1", "INV_2")
        ]
    )
    wx = pd.DataFrame(
        [
            {
                "DATE_TIME": pd.Timestamp(ts),
                "PLANT_ID": 4135001,
                "SOURCE_KEY": "WX_1",
                "AMBIENT_TEMPERATURE": 25.0,
                "MODULE_TEMPERATURE": 25.0,
                "IRRADIATION": 0.0,
            }
            for ts in ("2020-06-07 23:45:00", "2020-06-08 00:00:00", "2020-06-13 00:00:00")
        ]
    )
    merged = assign_chronological_splits(
        add_diagnostic_and_temporal_features(
            merge_plant_generation_and_weather(gen, wx, plant_label="Fixture")
        ),
        train_end_exclusive=pd.Timestamp("2020-06-08 00:00:00"),
        val_end_exclusive=pd.Timestamp("2020-06-13 00:00:00"),
    )
    manifest = build_split_manifest(
        merged,
        train_end_exclusive=pd.Timestamp("2020-06-08 00:00:00"),
        val_end_exclusive=pd.Timestamp("2020-06-13 00:00:00"),
    )
    assert manifest["partitions"]["train"]["rows"] == 2
    assert manifest["partitions"]["validation"]["rows"] == 2
    assert manifest["partitions"]["test"]["rows"] == 2
    assert manifest["timestamp_overlap_checks"]["zero_timestamp_leakage_verified"] is True


def test_feature_leakage_prevention() -> None:
    """Regression feature lists must exclude target and target-derived columns."""
    assert_feature_contracts()
    assert TARGET_COLUMN == "AC_POWER"
    assert SIMPLE_REGRESSION_FEATURES == ("IRRADIATION",)
    assert MULTIPLE_REGRESSION_FEATURES == (
        "IRRADIATION",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
    )
    assert set(SIMPLE_REGRESSION_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert set(MULTIPLE_REGRESSION_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)


def test_deterministic_ordering_and_reproducible_csv_hash(tmp_path: Path) -> None:
    """Shuffled input rows must yield identical sorted CSV output and SHA-256 checksums."""
    gen = _sample_generation_df()
    wx = _sample_weather_df()

    df_a = assign_chronological_splits(
        add_diagnostic_and_temporal_features(
            merge_plant_generation_and_weather(gen, wx, plant_label="A")
        ),
        train_end_exclusive=pd.Timestamp("2020-06-08 00:00:00"),
        val_end_exclusive=pd.Timestamp("2020-06-13 00:00:00"),
    )
    df_b = assign_chronological_splits(
        add_diagnostic_and_temporal_features(
            merge_plant_generation_and_weather(
                gen.sample(frac=1.0, random_state=99),
                wx.sample(frac=1.0, random_state=77),
                plant_label="B",
            )
        ),
        train_end_exclusive=pd.Timestamp("2020-06-08 00:00:00"),
        val_end_exclusive=pd.Timestamp("2020-06-13 00:00:00"),
    )

    path_a = tmp_path / "out_a.csv"
    path_b = tmp_path / "out_b.csv"
    hash_a = write_deterministic_csv(df_a, path_a)
    hash_b = write_deterministic_csv(df_b, path_b)

    assert hash_a == hash_b
    assert hash_a == compute_sha256(path_a)
    written = pd.read_csv(path_a)
    assert written["INVERTER_ID"].tolist() == ["INV_A", "INV_B", "INV_A"]
