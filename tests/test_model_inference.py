"""Unit and optional integration tests for Phase 3 serialization and inference."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.inference.predictor import SolarPowerPredictor
from ml.inference.validation import InferenceValidationError
from ml.preprocessing.schemas import MULTIPLE_REGRESSION_FEATURES, SIMPLE_REGRESSION_FEATURES
from ml.training.config import ModelTrainingError
from ml.training.linear_models import fit_ols_linear_regression
from ml.training.model_registry import (
    load_verified_model_artifact,
    save_model_artifact,
    write_model_registry,
)


def _build_and_register_mock_model(
    tmp_path: Path,
    training_objective: str = "observed_generation",
    feature_names: tuple[str, ...] = MULTIPLE_REGRESSION_FEATURES,
) -> tuple[Path, dict]:
    train_df = pd.DataFrame(
        {
            "IRRADIATION": [0.1, 0.3, 0.5, 0.8],
            "AMBIENT_TEMPERATURE": [22.0, 25.0, 28.0, 31.0],
            "MODULE_TEMPERATURE": [26.0, 34.0, 42.0, 52.0],
            "AC_POWER": [95.0, 300.0, 505.0, 810.0],
        }
    )
    fit_info = fit_ols_linear_regression(train_df, feature_names)
    model_id = "M2_test_mlr" if training_objective == "observed_generation" else "R2_test_ref"
    filename = f"{model_id}.joblib"
    metadata = {
        "model_id": model_id,
        "plant_id": 4135001,
        "model_type": (
            "simple_linear_regression"
            if feature_names == SIMPLE_REGRESSION_FEATURES
            else "multiple_linear_regression"
        ),
        "training_objective": training_objective,
        "feature_names": list(feature_names),
        "target_name": "AC_POWER",
        "coefficients": fit_info["coefficients"],
        "intercept": fit_info["intercept"],
        "training_feature_ranges": fit_info["training_feature_ranges"],
        "post_processing_policy": "clip_zero",
        "artifact_filename": filename,
    }
    models_dir = tmp_path / "models"
    sha = save_model_artifact(fit_info["estimator"], metadata, models_dir / filename)
    metadata["artifact_sha256"] = sha
    write_model_registry({model_id: metadata}, models_dir / "model_registry.json")
    return models_dir, fit_info


def test_serialization_equivalence_and_feature_ordering(tmp_path: Path) -> None:
    """Loaded Joblib artifact must reproduce pre-serialization predictions regardless of order."""
    models_dir, fit_info = _build_and_register_mock_model(tmp_path)
    predictor = SolarPowerPredictor.from_registry("M2_test_mlr", models_dir=models_dir)

    # Shuffled column order in dict & DataFrame
    sample_dict = {
        "MODULE_TEMPERATURE": 38.0,
        "IRRADIATION": 0.45,
        "AMBIENT_TEMPERATURE": 27.0,
    }
    res = predictor.predict(sample_dict, expected_plant_id=4135001)

    expected_x = np.array([[0.45, 27.0, 38.0]])
    expected_raw = float(fit_info["estimator"].predict(expected_x)[0])
    assert res.predictions_raw[0] == pytest.approx(expected_raw, abs=1e-12)
    assert res.predictions_applied[0] == pytest.approx(max(0.0, expected_raw), abs=1e-12)
    assert res.warnings == []


def test_inference_validation_rejects_bad_routing_and_inputs(tmp_path: Path) -> None:
    """Verify strict routing, missing/unexpected feature, and invalid/non-finite rejection."""
    models_dir, _ = _build_and_register_mock_model(tmp_path)

    with pytest.raises(InferenceValidationError, match="routing mismatch"):
        SolarPowerPredictor.from_registry(
            "M2_test_mlr", models_dir=models_dir, expected_plant_id=4136001
        )

    predictor = SolarPowerPredictor.from_registry("M2_test_mlr", models_dir=models_dir)

    with pytest.raises(InferenceValidationError, match="Missing required"):
        predictor.predict({"IRRADIATION": 0.5, "AMBIENT_TEMPERATURE": 25.0})

    with pytest.raises(InferenceValidationError, match="Unexpected inference"):
        predictor.predict(
            {
                "IRRADIATION": 0.5,
                "AMBIENT_TEMPERATURE": 25.0,
                "MODULE_TEMPERATURE": 35.0,
                "DC_POWER": 500.0,
            }
        )

    with pytest.raises(InferenceValidationError, match="invalid non-numeric"):
        predictor.predict(
            {
                "IRRADIATION": "bad",
                "AMBIENT_TEMPERATURE": 25.0,
                "MODULE_TEMPERATURE": 35.0,
            }
        )

    with pytest.raises(InferenceValidationError, match="non-finite"):
        predictor.predict(
            {
                "IRRADIATION": float("inf"),
                "AMBIENT_TEMPERATURE": 25.0,
                "MODULE_TEMPERATURE": 35.0,
            }
        )


def test_out_of_range_and_operational_reference_warnings(tmp_path: Path) -> None:
    """Out-of-range inputs and low-irradiation op-ref queries emit explicit warnings."""
    models_dir, _ = _build_and_register_mock_model(
        tmp_path, training_objective="operational_reference"
    )
    predictor = SolarPowerPredictor.from_registry("R2_test_ref", models_dir=models_dir)

    res = predictor.predict(
        {
            "IRRADIATION": 0.0,  # below min 0.1 AND below 0.01 op-ref threshold
            "AMBIENT_TEMPERATURE": 25.0,
            "MODULE_TEMPERATURE": 25.0,  # below min 26.0
        }
    )
    assert any("Out-of-range input for 'IRRADIATION'" in w for w in res.warnings)
    assert any("Out-of-range input for 'MODULE_TEMPERATURE'" in w for w in res.warnings)
    assert any("Operational-reference domain warning" in w for w in res.warnings)


def test_registry_checksum_mismatch_and_corrupted_artifact(tmp_path: Path) -> None:
    """Tampered checksum or corrupted artifact structure must be rejected safely."""
    models_dir, _ = _build_and_register_mock_model(tmp_path)
    artifact_path = models_dir / "M2_test_mlr.joblib"

    # Tamper artifact bytes -> SHA-256 mismatch
    artifact_path.write_bytes(b"tampered-bytes")
    with pytest.raises(ModelTrainingError, match="SHA-256 mismatch"):
        load_verified_model_artifact("M2_test_mlr", models_dir)

    # Corrupted bundle structure even if checksum matches registry
    bad_bundle = {"unexpected_key": 123}
    joblib.dump(bad_bundle, artifact_path)
    from ml.preprocessing.loader import compute_sha256

    new_sha = compute_sha256(artifact_path)
    reg_path = models_dir / "model_registry.json"
    reg_text = reg_path.read_text(encoding="utf-8")
    old_sha = next(
        line.split('"')[3]
        for line in reg_text.splitlines()
        if "artifact_sha256" in line
    )
    reg_path.write_text(reg_text.replace(old_sha, new_sha), encoding="utf-8")

    with pytest.raises(ModelTrainingError, match="Corrupted model bundle"):
        load_verified_model_artifact("M2_test_mlr", models_dir)


def test_real_registry_integration_if_present() -> None:
    """If Phase 3 artifacts exist locally, verify loading and single prediction cleanly."""
    models_dir = Path("models/phase3")
    if not (models_dir / "model_registry.json").is_file():
        pytest.skip("Generated Phase 3 models not present locally")

    p1_pred = SolarPowerPredictor.from_registry(
        "M1_plant_1_slr_observed", models_dir=models_dir, expected_plant_id=4135001
    )
    out = p1_pred.predict({"IRRADIATION": 0.5})
    assert out.sample_count == 1
    assert out.predictions_applied[0] >= 0.0
