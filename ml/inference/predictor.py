"""Checksum-verified local model loading and reproducible inference API."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.metrics import apply_prediction_policy
from ml.inference.validation import coerce_and_validate_features, validate_model_routing
from ml.training.config import PredictionPolicy
from ml.training.model_registry import load_verified_model_artifact


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output from SolarPowerPredictor."""

    model_id: str
    plant_id: int
    training_objective: str
    policy_applied: PredictionPolicy
    predictions_raw: list[float]
    predictions_applied: list[float]
    warnings: list[str]
    sample_count: int


class SolarPowerPredictor:
    """Verified local model wrapper for single and batch AC_POWER inference."""

    def __init__(self, estimator: Any, metadata: dict[str, Any]) -> None:
        self.estimator = estimator
        self.metadata = metadata

    @classmethod
    def from_registry(
        cls,
        model_id: str,
        models_dir: Path = Path("models/phase3"),
        expected_plant_id: int | None = None,
        registry_path: Path | None = None,
    ) -> "SolarPowerPredictor":
        """Verify artifact SHA-256 against registry before loading and check routing."""
        estimator, entry = load_verified_model_artifact(
            model_id=model_id,
            models_dir=models_dir,
            registry_path=registry_path,
        )
        validate_model_routing(entry, expected_plant_id=expected_plant_id)
        return cls(estimator=estimator, metadata=entry)

    def predict(
        self,
        inputs: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        policy: PredictionPolicy | None = None,
        expected_plant_id: int | None = None,
    ) -> PredictionResult:
        """Validate inputs, predict raw and policy-applied AC_POWER, and emit warnings."""
        validate_model_routing(self.metadata, expected_plant_id=expected_plant_id)
        x_matrix, warnings = coerce_and_validate_features(inputs, self.metadata)

        raw_preds = np.asarray(self.estimator.predict(x_matrix), dtype=float)
        active_policy: PredictionPolicy = policy or self.metadata.get(
            "post_processing_policy", "clip_zero"
        )
        applied_preds = apply_prediction_policy(raw_preds, active_policy)

        return PredictionResult(
            model_id=str(self.metadata["model_id"]),
            plant_id=int(self.metadata["plant_id"]),
            training_objective=str(self.metadata["training_objective"]),
            policy_applied=active_policy,
            predictions_raw=[float(v) for v in raw_preds.tolist()],
            predictions_applied=[float(v) for v in applied_preds.tolist()],
            warnings=warnings,
            sample_count=int(raw_preds.shape[0]),
        )
