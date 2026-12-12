"""Manually checkable native-power integration and coverage rules."""

import pandas as pd
import pytest

from ml.analytics.energy import integrate_deficits


def _endpoint(time: str, deficit: float, event: str = "EV000001") -> dict:
    return {
        "DATE_TIME": pd.Timestamp(time),
        "PLANT_ID": 4135001,
        "INVERTER_ID": "A",
        "positive_reference_deficit": deficit,
        "energy_eligible_endpoint": True,
        "CONTINUITY_STATUS": "nominal_15min",
        "statistical_deviation": True,
        "statistical_deviation_event_id": event,
        "reference_gap_event_id": event,
        "zero_output_event_id": "",
    }


def test_trapezoid_manual_fixture_and_no_signal_double_counting() -> None:
    frame = pd.DataFrame([_endpoint("2020-06-08 08:00", 400), _endpoint("2020-06-08 08:15", 600)])
    ledger, summary = integrate_deficits(
        frame, pd.Timestamp("2020-06-08 08:00"), pd.Timestamp("2020-06-08 08:30")
    )
    assert summary["possible_inverter_intervals"] == 1
    assert summary["covered_inverter_hours"] == pytest.approx(0.25)
    assert summary["plant_clock_hours_per_plant"] == pytest.approx(0.25)
    assert summary["total_native_power_unit_hours"] == pytest.approx(125)
    assert summary["persistent_event_native_power_unit_hours"] == pytest.approx(125)
    assert ledger["persistent_event_interval"].sum() == 1


def test_gap_boundary_and_empty_eligible_population() -> None:
    frame = pd.DataFrame([_endpoint("2020-06-08 08:00", 400), _endpoint("2020-06-08 08:30", 600)])
    _, summary = integrate_deficits(
        frame, pd.Timestamp("2020-06-08 08:00"), pd.Timestamp("2020-06-08 08:45")
    )
    assert summary["covered_inverter_intervals"] == 0
    assert summary["total_native_power_unit_hours"] is None
    assert summary["status"] == "unavailable_no_eligible_intervals"
    assert summary["excluded_inverter_intervals"] == 2


def test_integral_requires_both_endpoints_inside_window() -> None:
    frame = pd.DataFrame(
        [
            _endpoint("2020-06-08 07:45", 900),
            _endpoint("2020-06-08 08:00", 400),
            _endpoint("2020-06-08 08:15", 600),
        ]
    )
    _, summary = integrate_deficits(
        frame, pd.Timestamp("2020-06-08 08:00"), pd.Timestamp("2020-06-08 08:30")
    )
    assert summary["total_native_power_unit_hours"] == pytest.approx(125)
