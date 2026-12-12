"""Dual-model prediction, applicability, and independent monitoring signals."""

from typing import Any

import numpy as np
import pandas as pd

from ml.inference.predictor import SolarPowerPredictor
from ml.monitoring.calibration import BinThreshold
from ml.monitoring.config import MODEL_IDS, MonitoringPolicy, irradiation_bin


def _within_range(value: float, metadata: dict[str, Any]) -> bool:
    bounds = metadata["training_feature_ranges"]["IRRADIATION"]
    return float(bounds["min"]) <= value <= float(bounds["max"])


def evaluate_observations(
    frame: pd.DataFrame,
    predictors: dict[int, tuple[SolarPowerPredictor, SolarPowerPredictor]],
    thresholds: dict[tuple[int, str], BinThreshold],
    policy: MonitoringPolicy,
) -> pd.DataFrame:
    """Evaluate existing observations; missing slots are handled by availability analysis."""
    rows: list[dict[str, Any]] = []
    ordered = frame.sort_values(["PLANT_ID", "INVERTER_ID", "DATE_TIME"]).reset_index(drop=True)
    observed_predictions: dict[int, float] = {}
    reference_predictions: dict[int, float] = {}
    for plant_id, (observed, reference) in predictors.items():
        plant_rows = ordered.loc[ordered["PLANT_ID"] == plant_id]
        for predictor, destination in (
            (observed, observed_predictions),
            (reference, reference_predictions),
        ):
            bounds = predictor.metadata["training_feature_ranges"]["IRRADIATION"]
            valid = plant_rows.loc[
                plant_rows["IRRADIATION"].between(bounds["min"], bounds["max"])
                & np.isfinite(plant_rows["IRRADIATION"])
            ]
            if len(valid):
                prediction = predictor.predict(
                    valid[["IRRADIATION"]], expected_plant_id=plant_id
                ).predictions_applied
                destination.update(zip(valid.index.tolist(), prediction, strict=True))
    for row_index, record in enumerate(ordered.itertuples(index=False)):
        item = record._asdict()
        plant_id = int(item["PLANT_ID"])
        if plant_id not in predictors:
            raise ValueError(f"Unsupported plant ID {plant_id}")
        observed, reference = predictors[plant_id]
        irr = float(item["IRRADIATION"])
        actual = float(item["AC_POWER"])
        result: dict[str, Any] = {
            "DATE_TIME": pd.Timestamp(item["DATE_TIME"]),
            "PLANT_ID": plant_id,
            "INVERTER_ID": str(item["INVERTER_ID"]),
            "IRRADIATION": irr,
            "AC_POWER": actual,
            "CONTINUITY_STATUS": item.get("CONTINUITY_STATUS"),
            "INTERVAL_MINUTES": item.get("INTERVAL_MINUTES"),
            "observed_model_id": MODEL_IDS[plant_id][0],
            "reference_model_id": MODEL_IDS[plant_id][1],
            "observed_prediction": None,
            "reference_prediction": None,
            "observed_residual": None,
            "reference_residual": None,
            "positive_reference_deficit": None,
            "relative_reference_gap_pct": None,
            "relative_gap_unavailable_reason": None,
            "irradiation_bin": irradiation_bin(irr),
            "prediction_applicability": "unsupported",
            "eligibility_reason": "unsupported_input",
            "monitoring_eligible": False,
            "energy_eligible_endpoint": False,
            "statistical_deviation": False,
            "reference_gap": False,
            "zero_output": False,
            "residual_threshold": None,
            "absolute_deficit_floor": None,
            "denominator_floor": None,
            "warnings": "",
            "status": "unsupported_input",
        }
        if not np.isfinite(irr) or not np.isfinite(actual) or irr < 0 or actual < 0:
            result["warnings"] = "Invalid, non-finite, or negative input"
            rows.append(result)
            continue
        if row_index in observed_predictions:
            result["observed_prediction"] = observed_predictions[row_index]
            result["observed_residual"] = actual - observed_predictions[row_index]
        if irr == 0:
            result["eligibility_reason"] = "nighttime_zero_irradiation"
            result["prediction_applicability"] = "observed_only_nighttime"
            result["status"] = "insufficient_irradiation"
            rows.append(result)
            continue
        if irr < policy.irradiation_cutoff:
            result["eligibility_reason"] = "low_irradiation"
            result["status"] = "insufficient_irradiation"
            rows.append(result)
            continue
        if result["observed_prediction"] is None or not _within_range(irr, reference.metadata):
            result["eligibility_reason"] = "outside_model_training_range"
            result["warnings"] = "Irradiation outside observed or reference training range"
            rows.append(result)
            continue
        ref = reference_predictions[row_index]
        deficit = max(0.0, ref - actual)
        result["reference_prediction"] = ref
        result["reference_residual"] = actual - ref
        result["positive_reference_deficit"] = deficit
        result["prediction_applicability"] = "supported"
        result["monitoring_eligible"] = True
        threshold = thresholds.get((plant_id, result["irradiation_bin"]))
        if threshold is not None:
            result["residual_threshold"] = threshold.residual_threshold
            result["absolute_deficit_floor"] = threshold.absolute_deficit_floor
            result["denominator_floor"] = threshold.denominator_floor
        result["zero_output"] = bool(actual == 0)
        if (
            threshold is None
            or threshold.denominator_floor is None
            or ref <= threshold.denominator_floor
        ):
            result["relative_gap_unavailable_reason"] = "reference_prediction_below_floor"
            result["eligibility_reason"] = "insufficient_reference_denominator"
            result["status"] = "insufficient_evidence"
            rows.append(result)
            continue
        gap = 100.0 * deficit / ref
        result["relative_reference_gap_pct"] = gap
        result["energy_eligible_endpoint"] = True
        absolute_ok = deficit >= float(threshold.absolute_deficit_floor)
        relative_ok = gap >= policy.relative_gap_floor_pct
        result["reference_gap"] = bool(deficit > 0 and absolute_ok and relative_ok)
        if threshold.residual_threshold is None:
            result["eligibility_reason"] = "insufficient_calibration_evidence"
            result["status"] = (
                "potential_underperformance"
                if result["reference_gap"] or result["zero_output"]
                else "insufficient_evidence"
            )
            rows.append(result)
            continue
        result["eligibility_reason"] = "eligible"
        result["statistical_deviation"] = bool(
            result["reference_residual"] < threshold.residual_threshold
            and absolute_ok
            and relative_ok
        )
        result["status"] = (
            "potential_underperformance"
            if any(
                result[signal]
                for signal in ("statistical_deviation", "reference_gap", "zero_output")
            )
            else "no_unusual_deviation_detected"
        )
        rows.append(result)
    return pd.DataFrame(rows)
