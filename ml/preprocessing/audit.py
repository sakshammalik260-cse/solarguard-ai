"""Data quality, missingness, merge cardinality, and training-only statistical audits."""

from typing import Any

import numpy as np
import pandas as pd

from ml.preprocessing.schemas import (
    IRRADIATION_SENSITIVITY_THRESHOLDS,
    NOMINAL_INTERVAL_MINUTES,
    DatasetValidationError,
)


def _describe_series(series: pd.Series) -> dict[str, float | int]:
    """Return deterministic summary statistics for a numeric series."""
    clean = series.dropna()
    return {
        "count": int(clean.shape[0]),
        "min": round(float(clean.min()), 6),
        "p25": round(float(clean.quantile(0.25)), 6),
        "median": round(float(clean.median()), 6),
        "p75": round(float(clean.quantile(0.75)), 6),
        "max": round(float(clean.max()), 6),
        "mean": round(float(clean.mean()), 6),
        "std": round(float(clean.std(ddof=1)), 6) if clean.shape[0] > 1 else 0.0,
    }


def audit_merge_outer(
    gen_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    plant_label: str,
) -> dict[str, Any]:
    """Audit generation-to-weather alignment using a validated outer merge."""
    gen_plants = set(gen_df["PLANT_ID"].unique().tolist())
    wx_plants = set(wx_df["PLANT_ID"].unique().tolist())
    if gen_plants != wx_plants:
        raise DatasetValidationError(
            f"Cross-plant merge prevented for {plant_label}: "
            f"generation PLANT_ID={sorted(gen_plants)} vs weather PLANT_ID={sorted(wx_plants)}"
        )

    if wx_df.duplicated(subset=["PLANT_ID", "DATE_TIME"]).any():
        raise DatasetValidationError(
            f"Weather dataset for {plant_label} violates many-to-one uniqueness on "
            "['PLANT_ID', 'DATE_TIME']"
        )

    gen_prep = gen_df.rename(columns={"SOURCE_KEY": "INVERTER_ID"})
    wx_prep = wx_df.rename(columns={"SOURCE_KEY": "WEATHER_SOURCE_KEY"})

    outer = pd.merge(
        gen_prep,
        wx_prep,
        on=["PLANT_ID", "DATE_TIME"],
        how="outer",
        validate="many_to_one",
        indicator=True,
    )

    both_mask = outer["_merge"] == "both"
    left_mask = outer["_merge"] == "left_only"
    right_mask = outer["_merge"] == "right_only"

    matched_rows = int(both_mask.sum())
    unmatched_gen_rows = int(left_mask.sum())
    weather_only_rows = int(right_mask.sum())
    total_gen = int(gen_df.shape[0])
    total_wx = int(wx_df.shape[0])

    excluded_gen = [
        {
            "DATE_TIME": row["DATE_TIME"].strftime("%Y-%m-%d %H:%M:%S"),
            "PLANT_ID": int(row["PLANT_ID"]),
            "INVERTER_ID": str(row["INVERTER_ID"]),
            "DC_POWER": float(row["DC_POWER"]),
            "AC_POWER": float(row["AC_POWER"]),
        }
        for _, row in outer.loc[left_mask].sort_values(["DATE_TIME", "INVERTER_ID"]).iterrows()
    ]

    excluded_wx_ts = sorted(
        outer.loc[right_mask, "DATE_TIME"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
    )

    return {
        "plant_label": plant_label,
        "plant_id": int(next(iter(gen_plants))),
        "join_keys": ["PLANT_ID", "DATE_TIME"],
        "many_to_one_validated": True,
        "total_generation_rows": total_gen,
        "total_weather_rows": total_wx,
        "matched_generation_rows": matched_rows,
        "unmatched_generation_rows": unmatched_gen_rows,
        "weather_only_timestamps": weather_only_rows,
        "merge_coverage_pct_of_generation": round((matched_rows / total_gen) * 100.0, 4),
        "weather_utilization_pct_of_weather": round(
            ((total_wx - weather_only_rows) / total_wx) * 100.0, 4
        ),
        "excluded_generation_observations": excluded_gen,
        "excluded_weather_only_timestamps": excluded_wx_ts,
    }


def audit_missing_observations(
    gen_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    calendar_start: pd.Timestamp,
    calendar_end: pd.Timestamp,
    plant_label: str,
) -> dict[str, Any]:
    """Audit plant-level, weather-level, and inverter-level observation completeness."""
    expected_grid = pd.date_range(
        calendar_start,
        calendar_end,
        freq=f"{NOMINAL_INTERVAL_MINUTES}min",
    )
    expected_slots = int(len(expected_grid))

    gen_ts = pd.DatetimeIndex(gen_df["DATE_TIME"].drop_duplicates().sort_values())
    wx_ts = pd.DatetimeIndex(wx_df["DATE_TIME"].drop_duplicates().sort_values())

    missing_gen_ts = expected_grid.difference(gen_ts)
    missing_wx_ts = expected_grid.difference(wx_ts)

    inverters = sorted(gen_df["SOURCE_KEY"].unique().tolist())
    inverter_count = len(inverters)
    present_gen_slots = int(len(gen_ts))
    total_gen_rows = int(gen_df.shape[0])

    expected_at_available = inverter_count * present_gen_slots
    expected_on_grid = inverter_count * expected_slots

    per_inverter: list[dict[str, Any]] = []
    for inv_id in inverters:
        inv_ts = gen_df.loc[gen_df["SOURCE_KEY"] == inv_id, "DATE_TIME"].sort_values()
        observed = int(inv_ts.shape[0])
        diffs_min = inv_ts.diff().dropna().dt.total_seconds() / 60.0
        gap_diffs = diffs_min[diffs_min > NOMINAL_INTERVAL_MINUTES]
        max_gap = float(diffs_min.max()) if not diffs_min.empty else 0.0

        per_inverter.append(
            {
                "inverter_id": inv_id,
                "observed_rows": observed,
                "missing_at_available_plant_timestamps": present_gen_slots - observed,
                "coverage_pct_of_available_plant_timestamps": round(
                    (observed / present_gen_slots) * 100.0, 4
                ),
                "missing_on_expected_calendar_grid": expected_slots - observed,
                "coverage_pct_of_expected_calendar_grid": round(
                    (observed / expected_slots) * 100.0, 4
                ),
                "gap_events_gt_15min": int(gap_diffs.shape[0]),
                "max_gap_minutes": round(max_gap, 2),
            }
        )

    return {
        "plant_label": plant_label,
        "nominal_interval_minutes": NOMINAL_INTERVAL_MINUTES,
        "calendar_start": calendar_start.strftime("%Y-%m-%d %H:%M:%S"),
        "calendar_end": calendar_end.strftime("%Y-%m-%d %H:%M:%S"),
        "expected_calendar_slots": expected_slots,
        "missing_interpreted_as_zero_generation": False,
        "plant_generation_timestamps": {
            "present": present_gen_slots,
            "missing": int(len(missing_gen_ts)),
            "coverage_pct_of_expected_calendar_grid": round(
                (present_gen_slots / expected_slots) * 100.0, 4
            ),
        },
        "weather_sensor_timestamps": {
            "present": int(len(wx_ts)),
            "missing": int(len(missing_wx_ts)),
            "coverage_pct_of_expected_calendar_grid": round(
                (len(wx_ts) / expected_slots) * 100.0, 4
            ),
        },
        "inverter_observations": {
            "inverter_count": inverter_count,
            "actual_rows": total_gen_rows,
            "expected_at_available_plant_timestamps": expected_at_available,
            "missing_at_available_plant_timestamps": expected_at_available - total_gen_rows,
            "coverage_pct_of_available_plant_timestamps": round(
                (total_gen_rows / expected_at_available) * 100.0, 4
            ),
            "expected_on_full_calendar_grid": expected_on_grid,
            "missing_on_full_calendar_grid": expected_on_grid - total_gen_rows,
            "coverage_pct_of_full_calendar_grid": round(
                (total_gen_rows / expected_on_grid) * 100.0, 4
            ),
            "min_rows_per_inverter": min(item["observed_rows"] for item in per_inverter),
            "max_rows_per_inverter": max(item["observed_rows"] for item in per_inverter),
        },
        "per_inverter_completeness": per_inverter,
    }


def audit_structural_quality_and_units(
    gen_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    plant_label: str,
) -> dict[str, Any]:
    """Audit nulls, negatives, zeros, midnight yield carry-over, and DC/AC ratios."""
    pos_ac = gen_df.loc[gen_df["AC_POWER"] > 0]
    dc_ac_ratio = pos_ac["DC_POWER"] / pos_ac["AC_POWER"]
    midnight_rows = gen_df.loc[gen_df["DATE_TIME"].dt.hour == 0]

    return {
        "plant_label": plant_label,
        "generation_nulls": {col: int(v) for col, v in gen_df.isna().sum().items()},
        "weather_nulls": {col: int(v) for col, v in wx_df.isna().sum().items()},
        "generation_zeros": {
            col: int((gen_df[col] == 0).sum())
            for col in ("DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD")
        },
        "weather_zeros": {
            col: int((wx_df[col] == 0).sum())
            for col in ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION")
        },
        "midnight_hour_rows": int(midnight_rows.shape[0]),
        "midnight_daily_yield_gt_zero": int((midnight_rows["DAILY_YIELD"] > 0).sum()),
        "dc_to_ac_ratio_when_ac_gt_zero": {
            **_describe_series(dc_ac_ratio),
            "p05": round(float(dc_ac_ratio.quantile(0.05)), 6),
            "p95": round(float(dc_ac_ratio.quantile(0.95)), 6),
            "note": (
                "Empirical observation only; measurement units are not confirmed and "
                "source values are preserved without rescaling."
            ),
        },
    }


def compute_training_statistics(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute substantive EDA statistics strictly on the training partition."""
    if not set(train_df["SPLIT"].unique().tolist()).issubset({"train"}):
        raise DatasetValidationError(
            "compute_training_statistics must receive only SPLIT == 'train' observations"
        )

    plant_summaries: dict[str, Any] = {}
    for plant_id, plant_df in train_df.groupby("PLANT_ID", sort=True):
        plant_key = f"plant_{plant_id}"

        # Weather statistics computed strictly from unique plant-level weather timestamps
        # associated with matched generation observations in the training partition
        wx_unique = plant_df.drop_duplicates(subset=["PLANT_ID", "DATE_TIME"]).sort_values(
            "DATE_TIME"
        )
        weather_stats = {
            "scope": "unique_matched_plant_timestamps_in_train_partition",
            "note": (
                "Computed from unique plant-level weather timestamps associated with matched "
                "generation records in the training split (excludes weather-only timestamps "
                "without generation observations)."
            ),
            "unique_weather_timestamps": int(wx_unique.shape[0]),
            "AMBIENT_TEMPERATURE": _describe_series(wx_unique["AMBIENT_TEMPERATURE"]),
            "MODULE_TEMPERATURE": _describe_series(wx_unique["MODULE_TEMPERATURE"]),
            "IRRADIATION": _describe_series(wx_unique["IRRADIATION"]),
            "TEMP_DELTA": _describe_series(wx_unique["TEMP_DELTA"]),
        }

        generation_stats = {
            "inverter_observation_rows": int(plant_df.shape[0]),
            "AC_POWER": _describe_series(plant_df["AC_POWER"]),
            "DC_POWER": _describe_series(plant_df["DC_POWER"]),
            "DAILY_YIELD": _describe_series(plant_df["DAILY_YIELD"]),
        }

        corr_cols = [
            "AC_POWER",
            "IRRADIATION",
            "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE",
            "TEMP_DELTA",
        ]
        corr_matrix = plant_df[corr_cols].corr(method="pearson").round(6).to_dict()

        # Irradiation threshold sensitivity analysis for zero-AC observations (training-only)
        sensitivity: list[dict[str, Any]] = []
        for threshold in IRRADIATION_SENSITIVITY_THRESHOLDS:
            if threshold == 0.0:
                subset = plant_df.loc[plant_df["IRRADIATION"] > 0.0]
                rule = "IRRADIATION > 0.0"
            else:
                subset = plant_df.loc[plant_df["IRRADIATION"] >= threshold]
                rule = f"IRRADIATION >= {threshold:.2f}"
            total_above = int(subset.shape[0])
            zero_ac = int((subset["AC_POWER"] == 0).sum())
            pct_zero = round((zero_ac / total_above) * 100.0, 4) if total_above > 0 else 0.0
            sensitivity.append(
                {
                    "threshold": threshold,
                    "rule": rule,
                    "observations_meeting_threshold": total_above,
                    "zero_ac_power_count": zero_ac,
                    "zero_ac_power_pct": pct_zero,
                }
            )

        irr_zero_ac_pos = int(
            ((plant_df["IRRADIATION"] == 0) & (plant_df["AC_POWER"] > 0)).sum()
        )
        plant_summaries[plant_key] = {
            "plant_id": int(plant_id),
            "weather_stats_unique_plant_timestamps": weather_stats,
            "generation_stats_inverter_rows": generation_stats,
            "pearson_correlations": corr_matrix,
            "irradiation_threshold_sensitivity": sensitivity,
            "irradiation_zero_and_ac_positive_count": irr_zero_ac_pos,
        }

    return {
        "partition": "train",
        "total_training_rows": int(train_df.shape[0]),
        "plants": plant_summaries,
    }


def build_split_manifest(
    merged_all: pd.DataFrame,
    train_end_exclusive: pd.Timestamp,
    val_end_exclusive: pd.Timestamp,
) -> dict[str, Any]:
    """Verify chronological timestamp-grouped split integrity and emit manifest."""
    split_names = ("train", "validation", "test")
    split_ts_sets: dict[str, set[pd.Timestamp]] = {}
    partitions: dict[str, Any] = {}
    total_rows = int(merged_all.shape[0])

    for name in split_names:
        part = merged_all.loc[merged_all["SPLIT"] == name]
        ts_set = set(part["DATE_TIME"].unique().tolist())
        split_ts_sets[name] = ts_set

        by_plant: dict[str, Any] = {}
        for plant_id, pdf in part.groupby("PLANT_ID", sort=True):
            by_plant[f"plant_{int(plant_id)}"] = {
                "rows": int(pdf.shape[0]),
                "unique_timestamps": int(pdf["DATE_TIME"].nunique()),
                "min_timestamp": pdf["DATE_TIME"].min().strftime("%Y-%m-%d %H:%M:%S"),
                "max_timestamp": pdf["DATE_TIME"].max().strftime("%Y-%m-%d %H:%M:%S"),
            }

        partitions[name] = {
            "rows": int(part.shape[0]),
            "share_pct": round((part.shape[0] / total_rows) * 100.0, 4) if total_rows else 0.0,
            "unique_timestamps": len(ts_set),
            "min_timestamp": (
                part["DATE_TIME"].min().strftime("%Y-%m-%d %H:%M:%S") if not part.empty else None
            ),
            "max_timestamp": (
                part["DATE_TIME"].max().strftime("%Y-%m-%d %H:%M:%S") if not part.empty else None
            ),
            "by_plant": by_plant,
        }

    overlap_train_val = len(split_ts_sets["train"].intersection(split_ts_sets["validation"]))
    overlap_val_test = len(split_ts_sets["validation"].intersection(split_ts_sets["test"]))
    overlap_train_test = len(split_ts_sets["train"].intersection(split_ts_sets["test"]))

    if overlap_train_val or overlap_val_test or overlap_train_test:
        raise DatasetValidationError(
            "Timestamp leakage detected across chronological splits: "
            f"train/val={overlap_train_val}, val/test={overlap_val_test}, "
            f"train/test={overlap_train_test}"
        )

    # Verify strict chronological ordering across partitions
    if not merged_all.empty:
        max_train = max(split_ts_sets["train"]) if split_ts_sets["train"] else None
        min_val = min(split_ts_sets["validation"]) if split_ts_sets["validation"] else None
        max_val = max(split_ts_sets["validation"]) if split_ts_sets["validation"] else None
        min_test = min(split_ts_sets["test"]) if split_ts_sets["test"] else None
        if max_train and min_val and not (max_train < min_val):
            raise DatasetValidationError("Chronological violation between train and validation")
        if max_val and min_test and not (max_val < min_test):
            raise DatasetValidationError("Chronological violation between validation and test")

    return {
        "strategy": "common_midnight_aligned_chronological_timestamp_grouped",
        "boundaries": {
            "train_range": f"< {train_end_exclusive.strftime('%Y-%m-%d %H:%M:%S')}",
            "validation_range": (
                f">= {train_end_exclusive.strftime('%Y-%m-%d %H:%M:%S')} and "
                f"< {val_end_exclusive.strftime('%Y-%m-%d %H:%M:%S')}"
            ),
            "test_range": f">= {val_end_exclusive.strftime('%Y-%m-%d %H:%M:%S')}",
        },
        "total_rows": total_rows,
        "timestamp_overlap_checks": {
            "train_vs_validation_overlap": overlap_train_val,
            "validation_vs_test_overlap": overlap_val_test,
            "train_vs_test_overlap": overlap_train_test,
            "zero_timestamp_leakage_verified": True,
        },
        "partitions": partitions,
        "na_check_total_matches": bool(
            np.isclose(
                sum(p["rows"] for p in partitions.values()),
                total_rows,
            )
        ),
    }
