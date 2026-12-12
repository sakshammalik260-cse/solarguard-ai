"""Training-only, expanding-window residual calibration."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ml.monitoring.config import CALIBRATION_FOLDS, IRRADIATION_BINS, MODEL_IDS, MonitoringPolicy


@dataclass(frozen=True)
class BinThreshold:
    plant_id: int
    bin_name: str
    residual_threshold: float | None
    conditional_threshold: float | None
    denominator_floor: float | None
    absolute_deficit_floor: float | None
    observation_count: int
    timestamp_count: int
    day_count: int
    positive_output_count: int
    pooled_bins: tuple[str, ...]
    median_residual: float | None
    mad_residual: float | None


def _adequate(frame: pd.DataFrame, policy: MonitoringPolicy) -> bool:
    return bool(
        len(frame) >= policy.min_bin_observations
        and frame["DATE_TIME"].nunique() >= policy.min_bin_timestamps
        and frame["DATE_TIME"].dt.normalize().nunique() >= policy.min_bin_days
    )


def _pool_indices(index: int, count: int) -> list[int]:
    """Expand to the closest adjacent bin; ties go toward lower irradiation."""
    order = [index]
    radius = 1
    while len(order) < count:
        left, right = index - radius, index + radius
        if left >= 0:
            order.append(left)
        if right < count:
            order.append(right)
        radius += 1
    return order


def fold_scores(train_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fit temporary SLR estimators on past data and score future training rows."""
    frames: list[pd.DataFrame] = []
    manifest: list[dict[str, Any]] = []
    for plant_id, (observed_id, reference_id) in MODEL_IDS.items():
        plant = train_df.loc[train_df["PLANT_ID"] == plant_id].copy()
        for fold_index, (score_start, score_end) in enumerate(CALIBRATION_FOLDS, start=1):
            fit = plant.loc[plant["DATE_TIME"] < pd.Timestamp(score_start)].copy()
            score = plant.loc[
                (plant["DATE_TIME"] >= pd.Timestamp(score_start))
                & (plant["DATE_TIME"] < pd.Timestamp(score_end))
            ].copy()
            ref_fit = fit.loc[(fit["IRRADIATION"] >= 0.01) & (fit["AC_POWER"] > 0)]
            if fit.empty or ref_fit.empty or score.empty:
                raise ValueError(
                    f"Empty chronological calibration population: {plant_id}, {fold_index}"
                )
            if fit["DATE_TIME"].max() >= score["DATE_TIME"].min():
                raise ValueError("Calibration fitting/scoring timestamps overlap")
            x_fit = fit[["IRRADIATION"]].to_numpy(dtype=float)
            x_ref_fit = ref_fit[["IRRADIATION"]].to_numpy(dtype=float)
            observed = LinearRegression().fit(x_fit, fit["AC_POWER"].to_numpy(dtype=float))
            reference = LinearRegression().fit(x_ref_fit, ref_fit["AC_POWER"].to_numpy(dtype=float))
            minimum = float(ref_fit["IRRADIATION"].min())
            maximum = float(ref_fit["IRRADIATION"].max())
            score["FOLD"] = fold_index
            score["REFERENCE_PREDICTION"] = reference.predict(
                score[["IRRADIATION"]].to_numpy(dtype=float)
            )
            score["OBSERVED_PREDICTION"] = np.maximum(
                0.0, observed.predict(score[["IRRADIATION"]].to_numpy(dtype=float))
            )
            score["SUPPORTED"] = score["IRRADIATION"].between(minimum, maximum)
            score["ELIGIBLE"] = (score["IRRADIATION"] >= 0.01) & score["SUPPORTED"]
            score["REFERENCE_RESIDUAL"] = score["AC_POWER"] - score["REFERENCE_PREDICTION"]
            frames.append(score)
            eligible = score.loc[score["ELIGIBLE"]]
            manifest.append(
                {
                    "plant_id": plant_id,
                    "fold": fold_index,
                    "observed_model_family": observed_id,
                    "reference_model_family": reference_id,
                    "fit_end_exclusive": score_start,
                    "score_start": score_start,
                    "score_end_exclusive": score_end,
                    "fit_rows": len(fit),
                    "reference_fit_rows": len(ref_fit),
                    "score_rows": len(score),
                    "eligible_score_rows": len(eligible),
                    "excluded_outside_reference_range": int(
                        ((score["IRRADIATION"] >= 0.01) & ~score["SUPPORTED"]).sum()
                    ),
                    "reference_irradiation_range": {"min": minimum, "max": maximum},
                    "observed_irradiation_range": {
                        "min": float(fit["IRRADIATION"].min()),
                        "max": float(fit["IRRADIATION"].max()),
                    },
                    "eligible_reference_residual_median": (
                        float(eligible["REFERENCE_RESIDUAL"].median()) if len(eligible) else None
                    ),
                }
            )
    return pd.concat(frames, ignore_index=True), manifest


def calibrate_thresholds(
    scores: pd.DataFrame, policy: MonitoringPolicy
) -> tuple[dict[tuple[int, str], BinThreshold], list[dict[str, Any]]]:
    """Calculate linear-interpolated lower-tail thresholds with adjacent-bin fallback."""
    thresholds: dict[tuple[int, str], BinThreshold] = {}
    details: list[dict[str, Any]] = []
    for plant_id in MODEL_IDS:
        eligible = scores.loc[(scores["PLANT_ID"] == plant_id) & scores["ELIGIBLE"]].copy()
        eligible["BIN"] = pd.cut(
            eligible["IRRADIATION"],
            bins=[b[0] for b in IRRADIATION_BINS] + [np.inf],
            labels=[b[2] for b in IRRADIATION_BINS],
            right=False,
        )
        bins = [eligible.loc[eligible["BIN"] == item[2]] for item in IRRADIATION_BINS]
        for index, (_, _, bin_name) in enumerate(IRRADIATION_BINS):
            pooled: list[str] = []
            work = eligible.iloc[0:0]
            for neighbor in _pool_indices(index, len(bins)):
                work = pd.concat([work, bins[neighbor]], ignore_index=True)
                pooled.append(IRRADIATION_BINS[neighbor][2])
                if _adequate(work, policy):
                    break
            enough = _adequate(work, policy)
            residuals = work["REFERENCE_RESIDUAL"].to_numpy(dtype=float)
            positive = work.loc[work["AC_POWER"] > 0]
            ref_positive = work.loc[work["REFERENCE_PREDICTION"] > 0, "REFERENCE_PREDICTION"]
            scale = float(ref_positive.median()) if len(ref_positive) else None
            med = float(np.median(residuals)) if len(residuals) else None
            threshold = BinThreshold(
                plant_id=plant_id,
                bin_name=bin_name,
                residual_threshold=(
                    float(np.quantile(residuals, policy.lower_tail_quantile, method="linear"))
                    if enough and len(residuals)
                    else None
                ),
                conditional_threshold=(
                    float(
                        np.quantile(
                            positive["REFERENCE_RESIDUAL"].to_numpy(dtype=float),
                            policy.lower_tail_quantile,
                            method="linear",
                        )
                    )
                    if _adequate(positive, policy)
                    else None
                ),
                denominator_floor=max(1e-9, policy.denominator_scale_fraction * scale)
                if scale is not None
                else None,
                absolute_deficit_floor=policy.absolute_deficit_scale_fraction * scale
                if scale is not None
                else None,
                observation_count=len(work),
                timestamp_count=work["DATE_TIME"].nunique(),
                day_count=work["DATE_TIME"].dt.normalize().nunique(),
                positive_output_count=len(positive),
                pooled_bins=tuple(pooled),
                median_residual=med,
                mad_residual=float(np.median(np.abs(residuals - med))) if med is not None else None,
            )
            thresholds[(plant_id, bin_name)] = threshold
            details.append(asdict(threshold))
    return thresholds, details
