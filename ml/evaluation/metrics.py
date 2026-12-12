"""Evaluation metrics, clipping policy, and negative-prediction diagnostics."""

from typing import Any

import numpy as np
import numpy.typing as npt

from ml.training.config import ModelTrainingError, PredictionPolicy


def apply_prediction_policy(
    y_pred_raw: npt.ArrayLike,
    policy: PredictionPolicy,
) -> npt.NDArray[np.float64]:
    """Apply explicit post-processing policy ('raw' or 'clip_zero') without altering OLS fit."""
    preds = np.asarray(y_pred_raw, dtype=float)
    if policy == "raw":
        return preds.copy()
    if policy == "clip_zero":
        return np.maximum(0.0, preds)
    raise ModelTrainingError(f"Unsupported prediction post-processing policy: {policy}")


def compute_regression_metrics(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
) -> dict[str, float | int | None]:
    """Compute MAE, MSE, RMSE, R², and mean signed residual with strict undefined guards."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if y_t.shape != y_p.shape or y_t.ndim != 1:
        raise ModelTrainingError("y_true and y_pred must be 1D arrays of identical length")

    n = int(y_t.shape[0])
    if n == 0:
        return {
            "sample_count": 0,
            "zero_power_count": 0,
            "zero_power_share_pct": None,
            "mae": None,
            "mse": None,
            "rmse": None,
            "r2": None,
            "mean_signed_residual": None,
        }

    if not np.isfinite(y_t).all() or not np.isfinite(y_p).all():
        raise ModelTrainingError("Non-finite values encountered in metric calculation")

    residuals = y_t - y_p
    sq_err = residuals**2
    mse = float(np.mean(sq_err))
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(mse))
    mean_signed_residual = float(np.mean(residuals))

    zero_count = int(np.sum(y_t == 0.0))
    zero_share_pct = float((zero_count / n) * 100.0)

    ss_res = float(np.sum(sq_err))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2: float | None = float(1.0 - (ss_res / ss_tot)) if n >= 2 and ss_tot > 0.0 else None

    return {
        "sample_count": n,
        "zero_power_count": zero_count,
        "zero_power_share_pct": round(zero_share_pct, 4),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mean_signed_residual": mean_signed_residual,
    }


def compute_negative_prediction_audit(
    y_pred_raw: npt.ArrayLike,
    irradiation: npt.ArrayLike,
) -> dict[str, Any]:
    """Audit frequency and magnitude of negative raw OLS predictions and behavior at IRR=0."""
    preds = np.asarray(y_pred_raw, dtype=float)
    irr = np.asarray(irradiation, dtype=float)
    n = int(preds.shape[0])
    neg_mask = preds < 0.0
    neg_count = int(np.sum(neg_mask))

    zero_irr_mask = irr == 0.0
    zero_irr_preds = preds[zero_irr_mask]
    zero_irr_count = int(zero_irr_preds.shape[0])

    return {
        "total_predictions": n,
        "negative_count": neg_count,
        "negative_pct": round((neg_count / n) * 100.0, 4) if n > 0 else None,
        "min_prediction": float(np.min(preds)) if n > 0 else None,
        "mean_negative_magnitude": (
            float(np.mean(np.abs(preds[neg_mask]))) if neg_count > 0 else None
        ),
        "zero_irradiation_behavior": {
            "count": zero_irr_count,
            "negative_count": int(np.sum(zero_irr_preds < 0.0)) if zero_irr_count > 0 else 0,
            "mean_raw_prediction": (
                float(np.mean(zero_irr_preds)) if zero_irr_count > 0 else None
            ),
            "min_raw_prediction": (
                float(np.min(zero_irr_preds)) if zero_irr_count > 0 else None
            ),
            "max_raw_prediction": (
                float(np.max(zero_irr_preds)) if zero_irr_count > 0 else None
            ),
        },
    }
