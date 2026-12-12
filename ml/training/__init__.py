"""Linear regression training, baselines, and verified artifact registry (Phase 3)."""

from ml.training.baselines import ConstantPowerBaseline
from ml.training.config import (
    DEFAULT_PREDICTION_POLICY,
    MODEL_SPECS,
    MODEL_SPECS_BY_ID,
    PARSIMONY_TOLERANCE,
    ModelTrainingError,
    PartitionIsolationError,
)
from ml.training.trainer import run_phase3_training

__all__ = [
    "ConstantPowerBaseline",
    "DEFAULT_PREDICTION_POLICY",
    "MODEL_SPECS",
    "MODEL_SPECS_BY_ID",
    "ModelTrainingError",
    "PARSIMONY_TOLERANCE",
    "PartitionIsolationError",
    "run_phase3_training",
]
