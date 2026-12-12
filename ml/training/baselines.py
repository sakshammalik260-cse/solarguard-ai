"""Constant baseline predictors for Phase 3 scientific comparison."""

from typing import Literal

import numpy as np
import numpy.typing as npt

from ml.training.config import ModelTrainingError


class ConstantPowerBaseline:
    """Constant AC_POWER baseline predictor ('mean' or 'zero')."""

    def __init__(self, strategy: Literal["mean", "zero"] = "mean") -> None:
        if strategy not in ("mean", "zero"):
            raise ModelTrainingError(f"Unsupported baseline strategy: {strategy}")
        self.strategy = strategy
        self.constant_value_: float | None = None

    def fit(
        self,
        X: npt.ArrayLike,  # noqa: N803
        y: npt.ArrayLike,
    ) -> "ConstantPowerBaseline":
        """Fit constant baseline strictly using training target values."""
        y_arr = np.asarray(y, dtype=float)
        x_arr = np.asarray(X, dtype=float)
        if y_arr.ndim != 1 or y_arr.size == 0:
            raise ModelTrainingError("Baseline target y must be a non-empty 1D array")
        if x_arr.shape[0] != y_arr.shape[0]:
            raise ModelTrainingError("X and y must have matching row counts")
        if not np.isfinite(y_arr).all():
            raise ModelTrainingError("Baseline target y contains non-finite values")

        self.constant_value_ = float(np.mean(y_arr)) if self.strategy == "mean" else 0.0
        return self

    def predict(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:  # noqa: N803
        """Predict constant baseline value for every row in X."""
        if self.constant_value_ is None:
            raise ModelTrainingError("ConstantPowerBaseline must be fitted before calling predict")
        x_arr = np.asarray(X)
        n_rows = x_arr.shape[0]
        return np.full(shape=(n_rows,), fill_value=self.constant_value_, dtype=float)
