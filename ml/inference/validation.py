"""Strict inference input validation, routing checks, and domain warnings."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ml.training.config import OPERATIONAL_REF_MIN_IRRADIATION


class InferenceValidationError(ValueError):
    """Raised when inference inputs or routing violate model feature contracts."""


def validate_model_routing(metadata: Mapping[str, Any], expected_plant_id: int | None) -> None:
    """Verify the loaded model matches the requested solar plant identifier."""
    if expected_plant_id is not None and int(metadata["plant_id"]) != int(expected_plant_id):
        raise InferenceValidationError(
            f"Model routing mismatch: model '{metadata['model_id']}' belongs to "
            f"PLANT_ID={metadata['plant_id']}, not {expected_plant_id}"
        )


def coerce_and_validate_features(
    inputs: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Validate exact feature contract, numeric finiteness, ordering, and domain warnings."""
    expected_features = list(metadata.get("feature_names", []))
    model_type = metadata.get("model_type", "")

    if isinstance(inputs, Mapping):
        frame = pd.DataFrame([dict(inputs)])
    elif isinstance(inputs, pd.DataFrame):
        frame = inputs.copy()
    elif isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
        if len(inputs) == 0:
            raise InferenceValidationError("Inference input batch cannot be empty")
        frame = pd.DataFrame([dict(row) for row in inputs])
    else:
        raise InferenceValidationError(
            "Inference inputs must be a DataFrame, mapping, or sequence of mappings"
        )

    if frame.empty:
        raise InferenceValidationError("Inference input DataFrame contains zero rows")

    # Constant baseline models require zero weather features (only row count matters)
    if model_type in ("baseline_mean", "baseline_zero"):
        return np.zeros((len(frame), 1), dtype=float), []

    actual_cols = set(frame.columns.astype(str).tolist())
    expected_set = set(expected_features)

    missing = sorted(expected_set - actual_cols)
    if missing:
        raise InferenceValidationError(f"Missing required inference features: {missing}")

    unexpected = sorted(actual_cols - expected_set)
    if unexpected:
        raise InferenceValidationError(f"Unexpected inference features provided: {unexpected}")

    # Enforce deterministic feature ordering matching model training matrix
    ordered_df = frame.loc[:, expected_features].copy()
    for col in expected_features:
        if ordered_df[col].isna().any():
            raise InferenceValidationError(
                f"Inference feature '{col}' contains missing/null values"
            )
        numeric = pd.to_numeric(ordered_df[col], errors="coerce")
        if numeric.isna().any():
            raise InferenceValidationError(
                f"Inference feature '{col}' contains invalid non-numeric values"
            )
        arr = numeric.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise InferenceValidationError(
                f"Inference feature '{col}' contains non-finite (inf/-inf) values"
            )
        ordered_df[col] = arr

    warnings: list[str] = []
    feature_ranges: Mapping[str, Mapping[str, float]] = metadata.get(
        "training_feature_ranges", {}
    )
    for col in expected_features:
        bounds = feature_ranges.get(col)
        if not bounds:
            continue
        col_min = float(bounds["min"])
        col_max = float(bounds["max"])
        vals = ordered_df[col].to_numpy(dtype=float)
        below_cnt = int(np.sum(vals < col_min))
        above_cnt = int(np.sum(vals > col_max))
        if below_cnt > 0 or above_cnt > 0:
            warnings.append(
                f"Out-of-range input for '{col}' (trained on [{col_min:.4f}, {col_max:.4f}]): "
                f"{below_cnt} below min, {above_cnt} above max."
            )

    if (
        metadata.get("training_objective") == "operational_reference"
        and "IRRADIATION" in ordered_df.columns
    ):
        irr_vals = ordered_df["IRRADIATION"].to_numpy(dtype=float)
        low_irr_cnt = int(np.sum(irr_vals < OPERATIONAL_REF_MIN_IRRADIATION))
        if low_irr_cnt > 0:
            warnings.append(
                f"Operational-reference domain warning: {low_irr_cnt} observation(s) have "
                f"IRRADIATION < {OPERATIONAL_REF_MIN_IRRADIATION:.2f}, outside the "
                "active-generation training domain."
            )

    return ordered_df.to_numpy(dtype=float), warnings
