"""Causal confirmation and independent inverter event fixtures."""

import pandas as pd

from ml.monitoring.config import MonitoringPolicy
from ml.monitoring.events import detect_events


def _row(time: str, inverter: str = "A", flag: bool = True) -> dict:
    return {
        "DATE_TIME": pd.Timestamp(time),
        "PLANT_ID": 4135001,
        "INVERTER_ID": inverter,
        "CONTINUITY_STATUS": "nominal_15min",
        "monitoring_eligible": True,
        "eligibility_reason": "eligible",
        "statistical_deviation": flag,
        "reference_gap": flag,
        "zero_output": False,
        "positive_reference_deficit": 50.0,
        "reference_model_id": "R1",
        "status": "potential_underperformance",
    }


def test_confirmation_occurs_on_third_observation_and_streams_are_separate() -> None:
    frame = pd.DataFrame(
        [
            _row("2020-06-08 08:00"),
            _row("2020-06-08 08:15"),
            _row("2020-06-08 08:30"),
            _row("2020-06-08 08:00", "B"),
            _row("2020-06-08 08:15", "B"),
        ]
    )
    out, events = detect_events(frame, MonitoringPolicy())
    assert len(events) == 2  # A has statistical and reference-gap events; B has neither.
    assert set(events["INVERTER_ID"]) == {"A"}
    assert set(events["confirmation_timestamp"]) == {pd.Timestamp("2020-06-08 08:30")}
    a = out.loc[out["INVERTER_ID"] == "A"].sort_values("DATE_TIME")
    assert a["statistical_deviation_confirmed_now"].tolist() == [False, False, True]
    assert a["status"].tolist() == ["potential_underperformance"] * 2 + [
        "persistent_potential_underperformance"
    ]


def test_gap_and_ineligible_observation_break_run() -> None:
    rows = [
        _row("2020-06-08 08:00"),
        _row("2020-06-08 08:15"),
        _row("2020-06-08 08:45"),
        _row("2020-06-08 09:00"),
    ]
    rows[2]["CONTINUITY_STATUS"] = "gap_detected"
    _, events = detect_events(pd.DataFrame(rows), MonitoringPolicy())
    assert events.empty
    rows.insert(2, _row("2020-06-08 08:30", flag=False))
    rows[2]["monitoring_eligible"] = False
    _, events = detect_events(pd.DataFrame(rows), MonitoringPolicy())
    assert events.empty
