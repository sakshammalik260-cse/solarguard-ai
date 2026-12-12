"""Exactly-once trapezoidal integration over supported adjacent observations."""

import math
from typing import Any

import pandas as pd


def integrate_deficits(
    observations: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end_exclusive: pd.Timestamp,
    interval_minutes: int = 15,
    roster: dict[int, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build one interval ledger row per inverter and expected adjacent slot pair."""
    start = pd.Timestamp(window_start)
    end = pd.Timestamp(window_end_exclusive)
    if (
        end <= start
        or type(interval_minutes) is not int
        or interval_minutes != 15
        or start != start.floor("15min")
        or end != end.floor("15min")
    ):
        raise ValueError("Invalid analysis window or interval duration")
    grid = pd.date_range(start, end, freq=f"{interval_minutes}min", inclusive="left")
    if observations.empty and not {"PLANT_ID", "INVERTER_ID", "DATE_TIME"} <= set(
        observations.columns
    ):
        observations = pd.DataFrame(columns=["PLANT_ID", "INVERTER_ID", "DATE_TIME"])
    records: list[dict[str, Any]] = []
    eligible_endpoint_pairs = 0
    columns = [
        "PLANT_ID",
        "INVERTER_ID",
        "start_timestamp",
        "end_timestamp",
        "duration_minutes",
        "coverage_status",
        "native_deficit_power_unit_hours",
        "statistical_flagged_native_hours",
        "persistent_event_native_hours",
        "statistical_flagged_interval",
        "persistent_event_interval",
    ]
    groups = {key: group for key, group in observations.groupby(["PLANT_ID", "INVERTER_ID"])}
    keys = (
        [(pid, inverter) for pid, inverters in roster.items() for inverter in inverters]
        if roster is not None
        else list(groups)
    )
    if len(keys) != len(set(keys)):
        raise ValueError("Inverter roster contains duplicate identifiers")
    if roster is not None and set(groups) - set(keys):
        raise ValueError("Observation contains an inverter outside the known roster")
    for plant_id, inverter_id in keys:
        group = groups.get((plant_id, inverter_id))
        if group is None:
            group = pd.DataFrame(columns=observations.columns)
        indexed = group.set_index("DATE_TIME")
        if not indexed.index.is_unique:
            raise ValueError("Duplicate inverter timestamps would double count energy")
        for left_time, right_time in zip(grid[:-1], grid[1:], strict=False):
            row: dict[str, Any] = {
                "PLANT_ID": plant_id,
                "INVERTER_ID": inverter_id,
                "start_timestamp": left_time,
                "end_timestamp": right_time,
                "duration_minutes": interval_minutes,
                "coverage_status": "excluded_missing_endpoint",
                "native_deficit_power_unit_hours": None,
                "statistical_flagged_native_hours": None,
                "persistent_event_native_hours": None,
                "statistical_flagged_interval": False,
                "persistent_event_interval": False,
            }
            if left_time in indexed.index and right_time in indexed.index:
                left, right = indexed.loc[left_time], indexed.loc[right_time]
                if bool(left["energy_eligible_endpoint"]) and bool(
                    right["energy_eligible_endpoint"]
                ):
                    eligible_endpoint_pairs += 1
                if not bool(left["energy_eligible_endpoint"]) or not bool(
                    right["energy_eligible_endpoint"]
                ):
                    row["coverage_status"] = "excluded_ineligible_or_unsupported"
                elif right["CONTINUITY_STATUS"] != "nominal_15min":
                    row["coverage_status"] = "excluded_invalid_continuity"
                else:
                    energy = (
                        (
                            float(left["positive_reference_deficit"])
                            + float(right["positive_reference_deficit"])
                        )
                        / 2.0
                        * interval_minutes
                        / 60.0
                    )
                    if not math.isfinite(energy) or energy < 0:
                        raise ValueError("Integrated deficit must be finite and nonnegative")
                    stat_flag = bool(
                        left["statistical_deviation"] and right["statistical_deviation"]
                    )
                    event_ids = []
                    for signal in ("statistical_deviation", "reference_gap", "zero_output"):
                        column = f"{signal}_event_id"
                        if (
                            column in indexed.columns
                            and left[column]
                            and left[column] == right[column]
                        ):
                            event_ids.append(left[column])
                    row.update(
                        {
                            "coverage_status": "covered",
                            "native_deficit_power_unit_hours": energy,
                            "statistical_flagged_interval": stat_flag,
                            "statistical_flagged_native_hours": energy if stat_flag else 0.0,
                            "persistent_event_interval": bool(event_ids),
                            "persistent_event_native_hours": energy if event_ids else 0.0,
                        }
                    )
            records.append(row)
    ledger = pd.DataFrame.from_records(records, columns=columns)
    covered = ledger.loc[ledger["coverage_status"] == "covered"]
    possible = len(ledger)
    covered_count = len(covered)

    def sum_column(name: str) -> float | None:
        return float(covered[name].sum()) if covered_count else None

    summary: dict[str, Any] = {
        "status": "available" if covered_count else "unavailable_no_eligible_intervals",
        "possible_inverter_intervals": possible,
        "covered_inverter_intervals": covered_count,
        "eligible_endpoint_pairs": eligible_endpoint_pairs,
        "coverage_pct_of_expected_grid": 100.0 * covered_count / possible if possible else None,
        "coverage_pct_of_eligible_endpoint_pairs": (
            100.0 * covered_count / eligible_endpoint_pairs if eligible_endpoint_pairs else None
        ),
        "unique_persistent_event_intervals": int(covered["persistent_event_interval"].sum()),
        "excluded_inverter_intervals": possible - covered_count,
        "possible_inverter_hours": possible * interval_minutes / 60.0,
        "covered_inverter_hours": covered_count * interval_minutes / 60.0,
        "excluded_inverter_hours": (possible - covered_count) * interval_minutes / 60.0,
        "plant_clock_hours_per_plant": max(0, len(grid) - 1) * interval_minutes / 60.0,
        "total_native_power_unit_hours": sum_column("native_deficit_power_unit_hours"),
        "statistical_flagged_native_power_unit_hours": sum_column(
            "statistical_flagged_native_hours"
        ),
        "persistent_event_native_power_unit_hours": sum_column("persistent_event_native_hours"),
        "coverage_status_counts": ledger["coverage_status"].value_counts().to_dict(),
    }
    return ledger, summary
