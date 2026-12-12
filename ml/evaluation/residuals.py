"""Validation residual diagnostics (observed minus predicted AC_POWER)."""

from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.metrics import compute_regression_metrics


def _residual_distribution_summary(residuals: np.ndarray) -> dict[str, float | int | None]:
    """Compute distribution summary for observed minus predicted residuals."""
    n = int(residuals.shape[0])
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "p05": None,
            "p25": None,
            "p75": None,
            "p95": None,
            "max": None,
            "skewness": None,
        }
    series = pd.Series(residuals)
    skew = float(series.skew()) if n >= 3 and float(series.std(ddof=1)) > 0.0 else None
    return {
        "count": n,
        "mean": float(np.mean(residuals)),
        "median": float(np.median(residuals)),
        "std": float(np.std(residuals, ddof=1)) if n > 1 else 0.0,
        "min": float(np.min(residuals)),
        "p05": float(np.quantile(residuals, 0.05)),
        "p25": float(np.quantile(residuals, 0.25)),
        "p75": float(np.quantile(residuals, 0.75)),
        "p95": float(np.quantile(residuals, 0.95)),
        "max": float(np.max(residuals)),
        "skewness": skew,
    }


def _binned_residual_stats(
    df: pd.DataFrame,
    group_col: str,
    y_col: str = "AC_POWER",
    pred_col: str = "PRED_APPLIED",
) -> list[dict[str, Any]]:
    """Compute residual summary grouped by categorical/binned column."""
    rows: list[dict[str, Any]] = []
    for label, grp in df.groupby(group_col, observed=True, sort=False):
        y_t = grp[y_col].to_numpy(dtype=float)
        y_p = grp[pred_col].to_numpy(dtype=float)
        res = y_t - y_p
        metrics = compute_regression_metrics(y_t, y_p)
        rows.append(
            {
                "bin": str(label),
                "sample_count": int(grp.shape[0]),
                "mean_signed_residual": metrics["mean_signed_residual"],
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "residual_std": float(np.std(res, ddof=1)) if len(res) > 1 else 0.0,
                "negative_residual_share_pct": round(float(np.mean(res < 0.0) * 100.0), 4),
            }
        )
    return rows


def analyze_validation_residuals(
    val_plant_df: pd.DataFrame,
    y_pred_raw: np.ndarray,
    y_pred_applied: np.ndarray,
    model_id: str,
    policy: str,
) -> dict[str, Any]:
    """Run structured residual diagnostics on validation data (observed - predicted)."""
    work = val_plant_df.copy()
    work["PRED_RAW"] = y_pred_raw
    work["PRED_APPLIED"] = y_pred_applied
    work["RESIDUAL"] = work["AC_POWER"] - work["PRED_APPLIED"]

    daytime_mask = work["IRRADIATION"] >= 0.01
    daytime_df = work.loc[daytime_mask].copy()

    # Irradiation regimes
    work["IRR_BIN"] = pd.cut(
        work["IRRADIATION"],
        bins=[-0.001, 0.0, 0.01, 0.20, 0.50, 10.0],
        labels=["0.0", "(0, 0.01)", "[0.01, 0.20)", "[0.20, 0.50)", ">= 0.50"],
    )

    # Temperature quartiles on daytime observations
    if not daytime_df.empty and daytime_df["AMBIENT_TEMPERATURE"].nunique() >= 4:
        daytime_df["AMB_TEMP_Q"] = pd.qcut(
            daytime_df["AMBIENT_TEMPERATURE"], q=4, duplicates="drop"
        )
        amb_bins = _binned_residual_stats(daytime_df, "AMB_TEMP_Q")
    else:
        amb_bins = []

    if not daytime_df.empty and daytime_df["MODULE_TEMPERATURE"].nunique() >= 4:
        daytime_df["MOD_TEMP_Q"] = pd.qcut(
            daytime_df["MODULE_TEMPERATURE"], q=4, duplicates="drop"
        )
        mod_bins = _binned_residual_stats(daytime_df, "MOD_TEMP_Q")
    else:
        mod_bins = []

    # Predicted power quartiles on daytime observations (heteroscedasticity check)
    if not daytime_df.empty and daytime_df["PRED_APPLIED"].nunique() >= 4:
        daytime_df["PRED_Q"] = pd.qcut(daytime_df["PRED_APPLIED"], q=4, duplicates="drop")
        pred_bins = _binned_residual_stats(daytime_df, "PRED_Q")
    else:
        pred_bins = []

    # Inverter-level residual dispersion
    inverter_rows: list[dict[str, Any]] = []
    for inv_id, inv_grp in work.groupby("INVERTER_ID", sort=True):
        inv_day = inv_grp.loc[inv_grp["IRRADIATION"] >= 0.01]
        overall_m = compute_regression_metrics(inv_grp["AC_POWER"], inv_grp["PRED_APPLIED"])
        day_m = compute_regression_metrics(inv_day["AC_POWER"], inv_day["PRED_APPLIED"])
        inverter_rows.append(
            {
                "inverter_id": str(inv_id),
                "overall_count": overall_m["sample_count"],
                "overall_rmse": overall_m["rmse"],
                "overall_mean_signed_residual": overall_m["mean_signed_residual"],
                "daytime_ge_0.01_count": day_m["sample_count"],
                "daytime_ge_0.01_rmse": day_m["rmse"],
                "daytime_ge_0.01_mean_signed_residual": day_m["mean_signed_residual"],
            }
        )

    # Zero-AC positive-irradiation observations (potential operational interruptions/overprediction)
    pos_irr_zero = work.loc[(work["IRRADIATION"] > 0.0) & (work["AC_POWER"] == 0.0)]
    ge01_zero = work.loc[(work["IRRADIATION"] >= 0.01) & (work["AC_POWER"] == 0.0)]

    return {
        "model_id": model_id,
        "prediction_policy": policy,
        "residual_definition": "observed_AC_POWER - predicted_AC_POWER",
        "overall_distribution": _residual_distribution_summary(
            work["RESIDUAL"].to_numpy(dtype=float)
        ),
        "daytime_ge_0.01_distribution": _residual_distribution_summary(
            daytime_df["RESIDUAL"].to_numpy(dtype=float)
        ),
        "by_irradiation_bin": _binned_residual_stats(work, "IRR_BIN"),
        "by_predicted_power_quartile_daytime": pred_bins,
        "by_ambient_temperature_quartile_daytime": amb_bins,
        "by_module_temperature_quartile_daytime": mod_bins,
        "by_hour": _binned_residual_stats(work.sort_values("HOUR"), "HOUR"),
        "by_inverter": inverter_rows,
        "positive_irradiation_zero_power_summary": {
            "irr_gt_0_zero_ac_count": int(pos_irr_zero.shape[0]),
            "irr_gt_0_zero_ac_mean_residual": (
                float(pos_irr_zero["RESIDUAL"].mean()) if not pos_irr_zero.empty else None
            ),
            "irr_ge_0.01_zero_ac_count": int(ge01_zero.shape[0]),
            "irr_ge_0.01_zero_ac_mean_residual": (
                float(ge01_zero["RESIDUAL"].mean()) if not ge01_zero.empty else None
            ),
            "interpretation_note": (
                "Negative residuals on positive-irradiation zero-power observations indicate "
                "model overprediction relative to zero output; they do not confirm equipment "
                "faults."
            ),
        },
    }
