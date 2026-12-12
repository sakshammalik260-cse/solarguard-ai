"""Continuous, inverter-isolated monitoring event detection."""

from typing import Any

import pandas as pd

from ml.monitoring.config import SIGNALS, MonitoringPolicy


def detect_events(
    observations: pd.DataFrame, policy: MonitoringPolicy
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return causal confirmation markers and retrospective qualifying event records."""
    work = observations.sort_values(["PLANT_ID", "INVERTER_ID", "DATE_TIME"]).copy()
    for signal in SIGNALS:
        work[f"{signal}_event_id"] = ""
        work[f"{signal}_confirmed_now"] = False
    events: list[dict[str, Any]] = []
    event_number = 0
    for (plant_id, inverter_id), group in work.groupby(["PLANT_ID", "INVERTER_ID"], sort=True):
        indices = group.index.tolist()
        for signal in SIGNALS:
            run: list[int] = []

            def close(
                reason: str,
                signal: str = signal,
                plant_id: int = plant_id,
                inverter_id: str = inverter_id,
            ) -> None:
                nonlocal event_number, run
                if len(run) >= policy.persistence_observations:
                    event_number += 1
                    event_id = f"EV{event_number:06d}"
                    series = work.loc[run]
                    confirmation_index = run[policy.persistence_observations - 1]
                    for index in run:
                        work.at[index, f"{signal}_event_id"] = event_id
                    for index in run[policy.persistence_observations - 1 :]:
                        work.at[index, f"{signal}_confirmed_now"] = True
                    deficits = series["positive_reference_deficit"].astype(float)
                    events.append(
                        {
                            "event_id": event_id,
                            "signal_type": signal,
                            "PLANT_ID": plant_id,
                            "INVERTER_ID": inverter_id,
                            "start_timestamp": series["DATE_TIME"].iloc[0],
                            "confirmation_timestamp": work.at[confirmation_index, "DATE_TIME"],
                            "last_observed_timestamp": series["DATE_TIME"].iloc[-1],
                            "observation_count": len(run),
                            "elapsed_duration_minutes": (len(run) - 1)
                            * policy.nominal_interval_minutes,
                            "maximum_deficit": float(deficits.max()),
                            "average_deficit": float(deficits.mean()),
                            "reference_model_id": series["reference_model_id"].iloc[0],
                            "termination_reason": reason,
                            "summary_is_retrospective": True,
                        }
                    )
                run = []

            for position, index in enumerate(indices):
                row = work.loc[index]
                flagged = bool(row["monitoring_eligible"]) and bool(row[signal])
                if run:
                    previous = work.loc[run[-1]]
                    continuous = (
                        row["DATE_TIME"] - previous["DATE_TIME"]
                        == pd.Timedelta(minutes=policy.nominal_interval_minutes)
                        and row["CONTINUITY_STATUS"] == "nominal_15min"
                    )
                    if not continuous:
                        close("timestamp_gap_or_missing_observation")
                    elif not flagged:
                        close(
                            "ineligible_observation"
                            if not row["monitoring_eligible"]
                            else "unflagged_observation"
                        )
                if flagged:
                    run.append(index)
                if position == len(indices) - 1:
                    close("analysis_window_end")
    confirmed_cols = [f"{signal}_confirmed_now" for signal in SIGNALS]
    work.loc[work[confirmed_cols].any(axis=1), "status"] = "persistent_potential_underperformance"
    return work, pd.DataFrame(events)
