"""Expected-grid coverage from authorized partitions and Phase 2 anti-join metadata."""

import json
from pathlib import Path
from typing import Any

import pandas as pd


def analyze_availability(
    frame: pd.DataFrame,
    roster: dict[int, list[str]],
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    merge_audit_path: Path,
) -> dict[str, Any]:
    """Count actual zeros separately from missing generation and weather observations."""
    audit = json.loads(merge_audit_path.read_text(encoding="utf-8"))["plants"]
    grid = pd.date_range(start, end_exclusive, freq="15min", inclusive="left")
    result: dict[str, Any] = {
        "window_start": str(start),
        "window_end_exclusive": str(end_exclusive),
        "plants": {},
    }
    for plant_id, inverters in roster.items():
        key = "plant_1" if plant_id == 4135001 else "plant_2"
        plant_audit = audit[key]
        merged = frame.loc[frame["PLANT_ID"] == plant_id]
        merged_times = set(merged["DATE_TIME"])
        merged_pairs = set(zip(merged["DATE_TIME"], merged["INVERTER_ID"], strict=True))
        unmatched = [
            item
            for item in plant_audit["excluded_generation_observations"]
            if start <= pd.Timestamp(item["DATE_TIME"]) < end_exclusive
        ]
        generation_pairs = merged_pairs | {
            (pd.Timestamp(item["DATE_TIME"]), item["INVERTER_ID"]) for item in unmatched
        }
        generation_times = merged_times | {pd.Timestamp(item["DATE_TIME"]) for item in unmatched}
        weather_only = {
            pd.Timestamp(value)
            for value in plant_audit["excluded_weather_only_timestamps"]
            if start <= pd.Timestamp(value) < end_exclusive
        }
        weather_times = merged_times | weather_only
        slots = len(grid)
        expected_inverter_slots = slots * len(inverters)
        generation_present = len(generation_pairs)
        merged_present = len(merged_pairs)
        result["plants"][str(plant_id)] = {
            "inverter_count": len(inverters),
            "expected_plant_slots": slots,
            "expected_inverter_slots": expected_inverter_slots,
            "plant_generation_present_slots": sum(t in generation_times for t in grid),
            "missing_plant_generation_slots": sum(t not in generation_times for t in grid),
            "weather_present_slots": sum(t in weather_times for t in grid),
            "missing_weather_slots": sum(t not in weather_times for t in grid),
            "generation_present_inverter_slots": generation_present,
            "missing_inverter_generation_slots": expected_inverter_slots - generation_present,
            "merged_modeling_present_inverter_slots": merged_present,
            "unavailable_merged_modeling_slots": expected_inverter_slots - merged_present,
            "generation_without_weather_rows": len(unmatched),
            "recorded_zero_generation_rows": int((merged["AC_POWER"] == 0).sum()),
            "generation_coverage_pct": 100 * generation_present / expected_inverter_slots
            if expected_inverter_slots
            else None,
            "merged_modeling_coverage_pct": 100 * merged_present / expected_inverter_slots
            if expected_inverter_slots
            else None,
            "source": "authorized processed partition plus Phase 2 anti-join metadata",
        }
    return result


def build_availability_grid(
    frame: pd.DataFrame,
    roster: dict[int, list[str]],
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    merge_audit_path: Path,
) -> pd.DataFrame:
    """Materialize expected inverter slots with explicit missing-data status."""
    audit = json.loads(merge_audit_path.read_text(encoding="utf-8"))["plants"]
    grid = pd.date_range(start, end_exclusive, freq="15min", inclusive="left")
    records: list[dict[str, Any]] = []
    for plant_id, inverters in roster.items():
        plant_audit = audit["plant_1" if plant_id == 4135001 else "plant_2"]
        merged = frame.loc[frame["PLANT_ID"] == plant_id]
        merged_pairs = {
            (row.DATE_TIME, row.INVERTER_ID): float(row.AC_POWER)
            for row in merged.itertuples(index=False)
        }
        unmatched_pairs = {
            (pd.Timestamp(item["DATE_TIME"]), item["INVERTER_ID"])
            for item in plant_audit["excluded_generation_observations"]
            if start <= pd.Timestamp(item["DATE_TIME"]) < end_exclusive
        }
        generation_times = {time for time, _ in set(merged_pairs) | unmatched_pairs}
        weather_times = {time for time, _ in merged_pairs} | {
            pd.Timestamp(value) for value in plant_audit["excluded_weather_only_timestamps"]
            if start <= pd.Timestamp(value) < end_exclusive
        }
        for timestamp in grid:
            for inverter_id in inverters:
                key = (timestamp, inverter_id)
                generation = key in merged_pairs or key in unmatched_pairs
                weather = timestamp in weather_times
                if key in merged_pairs:
                    data_status = (
                        "recorded_zero_generation"
                        if merged_pairs[key] == 0
                        else "observed_generation"
                    )
                    monitoring_status = "observed"
                elif key in unmatched_pairs:
                    data_status = "missing_weather_observation"
                    monitoring_status = "missing_data"
                elif timestamp not in generation_times:
                    data_status = "missing_plant_generation_timestamp"
                    monitoring_status = "missing_data"
                else:
                    data_status = "missing_inverter_generation_observation"
                    monitoring_status = "missing_data"
                records.append({
                    "DATE_TIME": timestamp,
                    "PLANT_ID": plant_id,
                    "INVERTER_ID": inverter_id,
                    "generation_present": generation,
                    "weather_present": weather,
                    "merged_modeling_present": key in merged_pairs,
                    "data_status": data_status,
                    "monitoring_status": monitoring_status,
                })
    return pd.DataFrame(records).sort_values(["PLANT_ID", "INVERTER_ID", "DATE_TIME"])
