"""Reconciled inverter and plant monitoring summaries."""

from typing import Any

import pandas as pd

from ml.monitoring.recommendations import recommend


def aggregate_results(
    observations: pd.DataFrame,
    events: pd.DataFrame,
    ledger: pd.DataFrame,
    roster: dict[int, list[str]],
    availability: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for plant_id, inverters in roster.items():
        for inverter_id in inverters:
            group = observations.loc[
                (observations["PLANT_ID"] == plant_id)
                & (observations["INVERTER_ID"] == inverter_id)
            ]
            inv_ledger = ledger.loc[
                (ledger["PLANT_ID"] == plant_id) & (ledger["INVERTER_ID"] == inverter_id)
            ]
            inv_events = (
                events.loc[
                    (events["PLANT_ID"] == plant_id) & (events["INVERTER_ID"] == inverter_id)
                ]
                if not events.empty
                else events
            )
            covered = inv_ledger.loc[inv_ledger["coverage_status"] == "covered"]
            expected = availability["plants"][str(plant_id)]["expected_plant_slots"]
            rows.append(
                {
                    "PLANT_ID": plant_id,
                    "INVERTER_ID": inverter_id,
                    "expected_observations": expected,
                    "modeling_observations": len(group),
                    "missing_modeling_observations": expected - len(group),
                    "eligible_observations": int((group["eligibility_reason"] == "eligible").sum()),
                    "statistical_deviations": int(group["statistical_deviation"].sum()),
                    "reference_gap_indicators": int(group["reference_gap"].sum()),
                    "zero_output_indicators": int(group["zero_output"].sum()),
                    "persistent_events": len(inv_events),
                    "covered_inverter_intervals": len(covered),
                    "native_power_unit_hours": float(
                        covered["native_deficit_power_unit_hours"].sum()
                    )
                    if len(covered)
                    else None,
                    "recommendations": recommend(group, len(inv_events), expected - len(group)),
                }
            )
    inverters = pd.DataFrame(rows).sort_values(["PLANT_ID", "INVERTER_ID"])
    plants: dict[str, Any] = {}
    for plant_id, group in inverters.groupby("PLANT_ID"):
        native_values = group["native_power_unit_hours"].dropna()
        plants[str(plant_id)] = {
            "inverter_count": len(group),
            "modeling_observations": int(group["modeling_observations"].sum()),
            "eligible_observations": int(group["eligible_observations"].sum()),
            "statistical_deviations": int(group["statistical_deviations"].sum()),
            "reference_gap_indicators": int(group["reference_gap_indicators"].sum()),
            "zero_output_indicators": int(group["zero_output_indicators"].sum()),
            "persistent_events": int(group["persistent_events"].sum()),
            "covered_inverter_intervals": int(group["covered_inverter_intervals"].sum()),
            "native_power_unit_hours": float(native_values.sum()) if len(native_values) else None,
        }
    return inverters, {"plants": plants}
