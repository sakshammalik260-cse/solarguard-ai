"""Ordinary Least Squares fitting, equation formatting, and multicollinearity diagnostics."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ml.preprocessing.schemas import MULTIPLE_REGRESSION_FEATURES, TARGET_COLUMN
from ml.training.config import ModelTrainingError
from ml.training.datasets import assert_allowed_regression_features


def format_regression_equation(
    intercept: float,
    coefficients: dict[str, float],
    target_name: str = TARGET_COLUMN,
) -> str:
    """Format complete human-readable OLS regression equation."""
    parts = [f"{target_name} = {intercept:.6f}"]
    for feature, coef in coefficients.items():
        sign = "+" if coef >= 0 else "-"
        parts.append(f" {sign} {abs(coef):.6f} * {feature}")
    return "".join(parts)


def compute_training_feature_ranges(
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Compute min, max, mean, and std for each training input feature."""
    ranges: dict[str, dict[str, float]] = {}
    for col in feature_names:
        series = train_df[col].astype(float)
        ranges[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
        }
    return ranges


def compute_training_residual_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int]:
    """Compute observed minus predicted residual summary statistics on training rows."""
    residuals = y_true - y_pred
    return {
        "count": int(residuals.shape[0]),
        "mean": float(np.mean(residuals)),
        "median": float(np.median(residuals)),
        "std": float(np.std(residuals, ddof=1)) if residuals.shape[0] > 1 else 0.0,
        "min": float(np.min(residuals)),
        "p05": float(np.quantile(residuals, 0.05)),
        "p95": float(np.quantile(residuals, 0.95)),
        "max": float(np.max(residuals)),
        "sse": float(np.sum(residuals**2)),
    }


def fit_ols_linear_regression(
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...],
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Fit Scikit-learn OLS LinearRegression strictly on allowed features."""
    assert_allowed_regression_features(feature_names)
    if train_df.empty:
        raise ModelTrainingError("Cannot fit OLS model on empty training DataFrame")

    x_train = train_df.loc[:, list(feature_names)].to_numpy(dtype=float)
    y_train = train_df[target_col].to_numpy(dtype=float)
    if not np.isfinite(x_train).all() or not np.isfinite(y_train).all():
        raise ModelTrainingError("Training matrix contains non-finite values")

    model = LinearRegression(fit_intercept=True)
    model.fit(x_train, y_train)

    y_pred_train = model.predict(x_train)
    intercept = float(model.intercept_)
    coefficients = {
        feat: float(coef)
        for feat, coef in zip(feature_names, model.coef_.tolist(), strict=True)
    }

    y_std = float(np.std(y_train, ddof=1)) if y_train.shape[0] > 1 else 0.0
    standardized_coefficients: dict[str, float | None] = {}
    for feat, coef in coefficients.items():
        x_std = float(np.std(train_df[feat].to_numpy(dtype=float), ddof=1))
        standardized_coefficients[feat] = (
            float(coef * x_std / y_std) if y_std > 0.0 and x_std > 0.0 else None
        )

    return {
        "estimator": model,
        "intercept": intercept,
        "coefficients": coefficients,
        "standardized_coefficients": standardized_coefficients,
        "equation": format_regression_equation(intercept, coefficients, target_col),
        "training_row_count": int(train_df.shape[0]),
        "training_feature_ranges": compute_training_feature_ranges(train_df, feature_names),
        "training_residual_stats": compute_training_residual_stats(y_train, y_pred_train),
    }


def compute_multicollinearity_diagnostics(
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...] = MULTIPLE_REGRESSION_FEATURES,
) -> dict[str, Any]:
    """Compute correlation matrix, VIFs, and raw vs standardized condition numbers."""
    assert_allowed_regression_features(feature_names)
    x_raw = train_df.loc[:, list(feature_names)].to_numpy(dtype=float)
    means = np.mean(x_raw, axis=0)
    stds = np.std(x_raw, axis=0, ddof=1)
    if np.any(stds == 0.0):
        raise ModelTrainingError(
            "Zero-variance feature encountered in multicollinearity diagnostics"
        )

    x_std = (x_raw - means) / stds
    n_rows = x_raw.shape[0]

    corr_df = train_df.loc[:, list(feature_names)].corr(method="pearson")
    corr_matrix = corr_df.to_numpy(dtype=float)
    vifs_arr = np.diag(np.linalg.inv(corr_matrix))

    design_raw_with_intercept = np.column_stack([np.ones(n_rows), x_raw])
    design_std_with_intercept = np.column_stack([np.ones(n_rows), x_std])

    return {
        "feature_names": list(feature_names),
        "training_row_count": int(n_rows),
        "feature_correlation_matrix": {
            row_f: {col_f: float(corr_df.loc[row_f, col_f]) for col_f in feature_names}
            for row_f in feature_names
        },
        "variance_inflation_factors": {
            feat: float(vif) for feat, vif in zip(feature_names, vifs_arr.tolist(), strict=True)
        },
        "condition_numbers": {
            "raw_design_with_intercept": float(np.linalg.cond(design_raw_with_intercept)),
            "standardized_design_with_intercept": float(
                np.linalg.cond(design_std_with_intercept)
            ),
            "standardized_features_no_intercept": float(np.linalg.cond(x_std)),
            "standardization_method": "z_score_sample_std_ddof_1",
            "note": (
                "Raw condition number reflects unstandardized variable scaling alongside "
                "collinearity; standardized condition numbers and VIFs isolate genuine "
                "linear dependence among predictors."
            ),
        },
    }
