"""Phase 4 calibration, eligibility, and independent signal fixtures."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ml.monitoring.calibration import BinThreshold, calibrate_thresholds, fold_scores
from ml.monitoring.config import MonitoringPolicy, irradiation_bin
from ml.monitoring.performance import evaluate_observations


class _Predictor:
    def __init__(self, intercept: float, minimum: float = 0.0) -> None:
        self.intercept = intercept
        self.metadata = {
            "training_feature_ranges": {
                "IRRADIATION": {
                    "min": minimum,
                    "max": 1.0,
                }
            }
        }

    def predict(self, inputs: pd.DataFrame, expected_plant_id: int):
        del expected_plant_id
        values = self.intercept + 100 * inputs["IRRADIATION"].to_numpy()
        return type("Prediction", (), {"predictions_applied": values.tolist()})()


def _threshold(value: float = -25.0) -> BinThreshold:
    return BinThreshold(
        4135001,
        "b20_plus",
        value,
        -10.0,
        1.0,
        5.0,
        250,
        30,
        4,
        200,
        ("b20_plus",),
        0.0,
        2.0,
    )


def _input(irradiation: list[float], actual: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "DATE_TIME": pd.date_range("2020-06-08", periods=len(actual), freq="15min"),
            "PLANT_ID": 4135001,
            "INVERTER_ID": "A",
            "IRRADIATION": irradiation,
            "AC_POWER": actual,
            "CONTINUITY_STATUS": ["initial"] + ["nominal_15min"] * (len(actual) - 1),
            "INTERVAL_MINUTES": [np.nan] + [15.0] * (len(actual) - 1),
        }
    )


def test_nighttime_precedence_and_independent_zero_signal() -> None:
    models = {4135001: (_Predictor(8), _Predictor(30, minimum=0.01))}
    frame = _input([0.0, 0.03, 0.5], [0.0, 0.0, 0.0])
    result = evaluate_observations(
        frame, models, {(4135001, "b20_plus"): _threshold(-1000)}, MonitoringPolicy()
    )
    assert result["eligibility_reason"].tolist() == [
        "nighttime_zero_irradiation",
        "low_irradiation",
        "eligible",
    ]
    assert result["observed_prediction"].iloc[0] == pytest.approx(8)
    assert pd.isna(result["reference_prediction"].iloc[0])
    assert not result["statistical_deviation"].iloc[2]
    assert result["reference_gap"].iloc[2]
    assert result["zero_output"].iloc[2]
    assert result["relative_reference_gap_pct"].iloc[2] == pytest.approx(100)


def test_residual_equal_to_quantile_does_not_breach() -> None:
    models = {4135001: (_Predictor(8), _Predictor(30, minimum=0.01))}
    # Reference prediction is 80; actual 50 gives residual exactly -30.
    result = evaluate_observations(
        _input([0.5], [50.0]),
        models,
        {(4135001, "b20_plus"): _threshold(-30.0)},
        MonitoringPolicy(),
    )
    assert result["reference_residual"].iloc[0] == pytest.approx(-30.0)
    assert result["reference_gap"].iloc[0]
    assert not result["statistical_deviation"].iloc[0]


def test_zero_reference_denominator_has_explicit_unavailable_gap() -> None:
    models = {4135001: (_Predictor(8), _Predictor(-50, minimum=0.01))}
    result = evaluate_observations(
        _input([0.5], [0.0]), models, {(4135001, "b20_plus"): _threshold()}, MonitoringPolicy()
    )
    assert result["reference_prediction"].iloc[0] == pytest.approx(0)
    assert pd.isna(result["relative_reference_gap_pct"].iloc[0])
    assert result["relative_gap_unavailable_reason"].iloc[0] == "reference_prediction_below_floor"
    assert not result["energy_eligible_endpoint"].iloc[0]


def test_quantile_linear_interpolation_strict_breach_and_sparse_pooling() -> None:
    times = pd.date_range("2020-05-29", periods=4, freq="D")
    frame = pd.DataFrame(
        {
            "PLANT_ID": 4135001,
            "DATE_TIME": times,
            "IRRADIATION": [0.02, 0.06, 0.12, 0.30],
            "AC_POWER": [10.0] * 4,
            "REFERENCE_PREDICTION": [20.0] * 4,
            "REFERENCE_RESIDUAL": [-40.0, -30.0, -20.0, -10.0],
            "ELIGIBLE": [True] * 4,
        }
    )
    policy = replace(
        MonitoringPolicy(), min_bin_observations=3, min_bin_timestamps=3, min_bin_days=3
    )
    thresholds, _ = calibrate_thresholds(frame, policy)
    first = thresholds[(4135001, "b01_05")]
    assert first.pooled_bins == ("b01_05", "b05_10", "b10_20")
    assert first.residual_threshold == pytest.approx(np.quantile([-40, -30, -20], 0.05))
    assert irradiation_bin(0.05) == "b05_10"
    sparse, _ = calibrate_thresholds(frame, replace(policy, min_bin_observations=20))
    assert sparse[(4135001, "b01_05")].residual_threshold is None


def test_fold_scores_exclude_out_of_range_scoring_rows() -> None:
    dates = pd.date_range("2020-05-15", "2020-06-07", freq="D")
    rows = []
    for plant in (4135001, 4136001):
        for date in dates:
            for inverter in ("A", "B"):
                irr = 0.8 if date == pd.Timestamp("2020-05-29") else 0.4
                rows.append(
                    {
                        "PLANT_ID": plant,
                        "DATE_TIME": date,
                        "INVERTER_ID": inverter,
                        "IRRADIATION": irr,
                        "AC_POWER": 100 + irr * 100,
                    }
                )
    scores, folds = fold_scores(pd.DataFrame(rows))
    assert len(folds) == 6
    assert all(item["fit_end_exclusive"] == item["score_start"] for item in folds)
    assert all(item["excluded_outside_reference_range"] >= 0 for item in folds)
    assert not scores.loc[scores["DATE_TIME"] == pd.Timestamp("2020-05-29"), "SUPPORTED"].any()


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("denominator_scale_fraction", 0),
        ("denominator_scale_fraction", float("inf")),
        ("absolute_deficit_scale_fraction", -1),
        ("absolute_deficit_scale_fraction", 2),
        ("min_bin_observations", 0),
        ("min_bin_timestamps", True),
        ("min_bin_days", 0),
        ("nominal_interval_minutes", 30),
        ("nominal_interval_minutes", True),
        ("persistence_observations", True),
        ("relative_gap_floor_pct", True),
        ("policy_version", "unapproved"),
    ],
)
def test_invalid_monitoring_policy_rejected(parameter: str, value: object) -> None:
    with pytest.raises(ValueError):
        MonitoringPolicy(**{parameter: value})
