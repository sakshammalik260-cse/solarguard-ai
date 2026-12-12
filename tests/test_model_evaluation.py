"""Unit tests for Phase 3 evaluation metrics, clipping, selection, and isolation."""

import json
from pathlib import Path

import numpy as np
import pytest

from ml.evaluation.evaluator import (
    assert_test_partition_untouched_in_phase3,
    select_best_plant_model,
)
from ml.evaluation.metrics import (
    apply_prediction_policy,
    compute_negative_prediction_audit,
    compute_regression_metrics,
)
from ml.training.config import ModelTrainingError, PartitionIsolationError
from ml.training.datasets import load_validation_dataset
from ml.training.model_registry import write_strict_json


def test_exact_metrics_and_undefined_r2_and_strict_json(tmp_path: Path) -> None:
    """Verify analytical MAE, MSE, RMSE, R², signed residual, and strict JSON nulls."""
    y_true = np.array([0.0, 100.0, 200.0, 300.0])
    y_pred = np.array([10.0, 90.0, 210.0, 290.0])
    m = compute_regression_metrics(y_true, y_pred)

    assert m["sample_count"] == 4
    assert m["zero_power_count"] == 1
    assert m["zero_power_share_pct"] == 25.0
    assert m["mae"] == pytest.approx(10.0)
    assert m["mse"] == pytest.approx(100.0)
    assert m["rmse"] == pytest.approx(10.0)
    assert m["mean_signed_residual"] == pytest.approx(0.0)
    # ss_tot = 50000, ss_res = 400 -> R2 = 1 - 400/50000 = 0.992
    assert m["r2"] == pytest.approx(0.992)

    # Constant zero target -> ss_tot == 0 -> undefined R² must be None
    m_undef = compute_regression_metrics(np.array([0.0, 0.0, 0.0]), np.array([1.0, 2.0, 3.0]))
    assert m_undef["r2"] is None

    # Empty sample -> all error metrics None
    m_empty = compute_regression_metrics(np.array([]), np.array([]))
    assert m_empty["sample_count"] == 0
    assert m_empty["mae"] is None
    assert m_empty["r2"] is None

    # Strict JSON output must succeed with no NaN/Infinity tokens
    json_path = tmp_path / "strict.json"
    write_strict_json({"undef": m_undef, "nan_val": float("nan")}, json_path)
    raw_text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text
    loaded = json.loads(raw_text)
    assert loaded["undef"]["r2"] is None
    assert loaded["nan_val"] is None


def test_clipping_policy_and_negative_prediction_audit() -> None:
    """Verify raw vs clip_zero and accurate negative-prediction audit statistics."""
    raw = np.array([-20.0, -5.0, 0.0, 50.0, 100.0])
    irr = np.array([0.0, 0.0, 0.01, 0.2, 0.5])

    assert np.array_equal(apply_prediction_policy(raw, "raw"), raw)
    clipped = apply_prediction_policy(raw, "clip_zero")
    assert np.array_equal(clipped, np.array([0.0, 0.0, 0.0, 50.0, 100.0]))

    audit = compute_negative_prediction_audit(raw, irr)
    assert audit["negative_count"] == 2
    assert audit["negative_pct"] == pytest.approx(40.0)
    assert audit["min_prediction"] == pytest.approx(-20.0)
    assert audit["mean_negative_magnitude"] == pytest.approx(12.5)
    assert audit["zero_irradiation_behavior"]["count"] == 2
    assert audit["zero_irradiation_behavior"]["negative_count"] == 2


def _mock_res_summary(mean_day: float = 0.0) -> dict:
    return {
        "overall_distribution": {"mean": mean_day},
        "daytime_ge_0.01_distribution": {"mean": mean_day},
        "by_inverter": [{"inverter_id": "INV_1", "daytime_ge_0.01_rmse": 10.0}],
    }


def test_deterministic_selection_parsimony_boundary_and_no_qualifying() -> None:
    """Verify exact 1.0% parsimony boundary and no-qualifying-model behavior."""
    baseline = {"all_eligible": {"mae": 300.0}, "irr_ge_0.01": {"rmse": 400.0}}

    # Case 1: SLR within 1.0% of MLR on BOTH daytime RMSE and overall MAE -> selects SLR
    slr_within = {
        "all_eligible": {"mae": 100.99, "rmse": 120.0, "r2": 0.9},
        "irr_ge_0.01": {"mae": 90.0, "rmse": 100.99, "r2": 0.9},
    }
    mlr_ref = {
        "all_eligible": {"mae": 100.0, "rmse": 119.0, "r2": 0.91},
        "irr_ge_0.01": {"mae": 89.0, "rmse": 100.0, "r2": 0.91},
    }
    sel1 = select_best_plant_model(
        4135001,
        baseline,
        "M1",
        slr_within,
        "M2",
        mlr_ref,
        _mock_res_summary(),
        _mock_res_summary(),
        parsimony_tolerance=0.01,
    )
    assert sel1["status"] == "selected"
    assert sel1["selected_model_id"] == "M1"

    # Case 2: SLR > 1.0% worse on daytime RMSE -> selects MLR
    slr_worse = {
        "all_eligible": {"mae": 100.5, "rmse": 120.0, "r2": 0.9},
        "irr_ge_0.01": {"mae": 90.0, "rmse": 101.05, "r2": 0.89},
    }
    sel2 = select_best_plant_model(
        4135001,
        baseline,
        "M1",
        slr_worse,
        "M2",
        mlr_ref,
        _mock_res_summary(),
        _mock_res_summary(),
        parsimony_tolerance=0.01,
    )
    assert sel2["status"] == "selected"
    assert sel2["selected_model_id"] == "M2"

    # Case 3: Neither candidate beats baseline -> no_qualifying_model
    bad_slr = {"all_eligible": {"mae": 310.0}, "irr_ge_0.01": {"rmse": 420.0}}
    bad_mlr = {"all_eligible": {"mae": 290.0}, "irr_ge_0.01": {"rmse": 410.0}}
    sel3 = select_best_plant_model(
        4136001,
        baseline,
        "M3",
        bad_slr,
        "M4",
        bad_mlr,
        _mock_res_summary(),
        _mock_res_summary(),
    )
    assert sel3["status"] == "no_qualifying_model"
    assert sel3["selected_model_id"] is None


@pytest.mark.parametrize(
    ("plant_id", "slr_id", "mlr_id", "slr_day", "mlr_day", "slr_mae", "mlr_mae"),
    [
        (4135001, "M1", "M2", 58.7637, 59.7321, 25.9861, 25.2755),
        (4136001, "M3", "M4", 279.2767, 279.5593, 113.0317, 108.0606),
    ],
)
def test_selection_rationale_distinguishes_daytime_rmse_from_overall_mae(
    plant_id: int,
    slr_id: str,
    mlr_id: str,
    slr_day: float,
    mlr_day: float,
    slr_mae: float,
    mlr_mae: float,
) -> None:
    """Selected SLR has lower daytime RMSE despite its higher overall MAE."""
    baseline = {"all_eligible": {"mae": 400.0}, "irr_ge_0.01": {"rmse": 500.0}}
    slr = {"all_eligible": {"mae": slr_mae}, "irr_ge_0.01": {"rmse": slr_day}}
    mlr = {"all_eligible": {"mae": mlr_mae}, "irr_ge_0.01": {"rmse": mlr_day}}
    selection = select_best_plant_model(
        plant_id,
        baseline,
        slr_id,
        slr,
        mlr_id,
        mlr,
        _mock_res_summary(),
        _mock_res_summary(),
    )
    assert selection["selected_model_id"] == slr_id
    assert "lower daytime RMSE" in selection["rationale"]
    assert "lower daytime RMSE / overall MAE" not in selection["rationale"]
    assert f"{slr_mae:.4f} vs {mlr_mae:.4f}" in selection["rationale"]


def test_validation_loader_blocks_test_partition(tmp_path: Path) -> None:
    """Evaluation must reject test.csv paths cleanly."""
    with pytest.raises(ModelTrainingError, match="test.csv"):
        assert_test_partition_untouched_in_phase3(tmp_path / "test.csv")

    with pytest.raises(PartitionIsolationError):
        load_validation_dataset(tmp_path / "test.csv")
