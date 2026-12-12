"""Configuration, model registry specifications, and selection constants for Phase 3."""

from dataclasses import dataclass
from typing import Literal

from ml.preprocessing.schemas import MULTIPLE_REGRESSION_FEATURES, SIMPLE_REGRESSION_FEATURES

ModelType = Literal[
    "baseline_mean",
    "baseline_zero",
    "simple_linear_regression",
    "multiple_linear_regression",
]
TrainingObjective = Literal["baseline", "observed_generation", "operational_reference"]
PredictionPolicy = Literal["raw", "clip_zero"]

MODEL_VERSION: str = "0.3.0"
DEFAULT_PREDICTION_POLICY: PredictionPolicy = "clip_zero"
PARSIMONY_TOLERANCE: float = 0.01  # 1.0% relative daytime RMSE and overall MAE tolerance
OPERATIONAL_REF_MIN_IRRADIATION: float = 0.01

PLANT_IDS: tuple[int, ...] = (4135001, 4136001)
PLANT_LABELS: dict[int, str] = {
    4135001: "Plant 1",
    4136001: "Plant 2",
}

EVALUATION_POPULATIONS: tuple[tuple[str, str], ...] = (
    ("all_eligible", "All eligible observations"),
    ("irr_gt_0", "IRRADIATION > 0"),
    ("irr_ge_0.01", "IRRADIATION >= 0.01"),
    ("irr_ge_0.05", "IRRADIATION >= 0.05"),
)


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a Phase 3 candidate or baseline predictor."""

    model_id: str
    plant_id: int
    model_type: ModelType
    training_objective: TrainingObjective
    feature_names: tuple[str, ...]
    artifact_filename: str
    description: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="B1_plant_1_mean_baseline",
        plant_id=4135001,
        model_type="baseline_mean",
        training_objective="baseline",
        feature_names=(),
        artifact_filename="B1_plant_1_mean_baseline.joblib",
        description="Plant 1 constant training-mean AC_POWER baseline",
    ),
    ModelSpec(
        model_id="B2_plant_2_mean_baseline",
        plant_id=4136001,
        model_type="baseline_mean",
        training_objective="baseline",
        feature_names=(),
        artifact_filename="B2_plant_2_mean_baseline.joblib",
        description="Plant 2 constant training-mean AC_POWER baseline",
    ),
    ModelSpec(
        model_id="Z1_plant_1_zero_baseline",
        plant_id=4135001,
        model_type="baseline_zero",
        training_objective="baseline",
        feature_names=(),
        artifact_filename="Z1_plant_1_zero_baseline.joblib",
        description="Plant 1 constant zero-power diagnostic baseline",
    ),
    ModelSpec(
        model_id="Z2_plant_2_zero_baseline",
        plant_id=4136001,
        model_type="baseline_zero",
        training_objective="baseline",
        feature_names=(),
        artifact_filename="Z2_plant_2_zero_baseline.joblib",
        description="Plant 2 constant zero-power diagnostic baseline",
    ),
    ModelSpec(
        model_id="M1_plant_1_slr_observed",
        plant_id=4135001,
        model_type="simple_linear_regression",
        training_objective="observed_generation",
        feature_names=SIMPLE_REGRESSION_FEATURES,
        artifact_filename="M1_plant_1_slr_observed.joblib",
        description="Plant 1 Simple Linear Regression trained on all observed rows",
    ),
    ModelSpec(
        model_id="M2_plant_1_mlr_observed",
        plant_id=4135001,
        model_type="multiple_linear_regression",
        training_objective="observed_generation",
        feature_names=MULTIPLE_REGRESSION_FEATURES,
        artifact_filename="M2_plant_1_mlr_observed.joblib",
        description="Plant 1 Multiple Linear Regression trained on all observed rows",
    ),
    ModelSpec(
        model_id="M3_plant_2_slr_observed",
        plant_id=4136001,
        model_type="simple_linear_regression",
        training_objective="observed_generation",
        feature_names=SIMPLE_REGRESSION_FEATURES,
        artifact_filename="M3_plant_2_slr_observed.joblib",
        description="Plant 2 Simple Linear Regression trained on all observed rows",
    ),
    ModelSpec(
        model_id="M4_plant_2_mlr_observed",
        plant_id=4136001,
        model_type="multiple_linear_regression",
        training_objective="observed_generation",
        feature_names=MULTIPLE_REGRESSION_FEATURES,
        artifact_filename="M4_plant_2_mlr_observed.joblib",
        description="Plant 2 Multiple Linear Regression trained on all observed rows",
    ),
    ModelSpec(
        model_id="R1_plant_1_slr_operational_ref",
        plant_id=4135001,
        model_type="simple_linear_regression",
        training_objective="operational_reference",
        feature_names=SIMPLE_REGRESSION_FEATURES,
        artifact_filename="R1_plant_1_slr_operational_ref.joblib",
        description=(
            "Plant 1 Simple Linear Regression operational-reference model "
            "(IRRADIATION >= 0.01 and AC_POWER > 0)"
        ),
    ),
    ModelSpec(
        model_id="R2_plant_1_mlr_operational_ref",
        plant_id=4135001,
        model_type="multiple_linear_regression",
        training_objective="operational_reference",
        feature_names=MULTIPLE_REGRESSION_FEATURES,
        artifact_filename="R2_plant_1_mlr_operational_ref.joblib",
        description=(
            "Plant 1 Multiple Linear Regression operational-reference model "
            "(IRRADIATION >= 0.01 and AC_POWER > 0)"
        ),
    ),
    ModelSpec(
        model_id="R3_plant_2_slr_operational_ref",
        plant_id=4136001,
        model_type="simple_linear_regression",
        training_objective="operational_reference",
        feature_names=SIMPLE_REGRESSION_FEATURES,
        artifact_filename="R3_plant_2_slr_operational_ref.joblib",
        description=(
            "Plant 2 Simple Linear Regression operational-reference model "
            "(IRRADIATION >= 0.01 and AC_POWER > 0)"
        ),
    ),
    ModelSpec(
        model_id="R4_plant_2_mlr_operational_ref",
        plant_id=4136001,
        model_type="multiple_linear_regression",
        training_objective="operational_reference",
        feature_names=MULTIPLE_REGRESSION_FEATURES,
        artifact_filename="R4_plant_2_mlr_operational_ref.joblib",
        description=(
            "Plant 2 Multiple Linear Regression operational-reference model "
            "(IRRADIATION >= 0.01 and AC_POWER > 0)"
        ),
    ),
)

MODEL_SPECS_BY_ID: dict[str, ModelSpec] = {spec.model_id: spec for spec in MODEL_SPECS}


class ModelTrainingError(ValueError):
    """Raised when training inputs, contracts, or fitting preconditions fail."""


class PartitionIsolationError(RuntimeError):
    """Raised if Phase 3 code attempts to access the reserved test partition."""
