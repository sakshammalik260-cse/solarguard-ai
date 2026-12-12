"""Unit and optional integration tests for Phase 3 linear regression training."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.preprocessing.schemas import MULTIPLE_REGRESSION_FEATURES, SIMPLE_REGRESSION_FEATURES
from ml.training.baselines import ConstantPowerBaseline
from ml.training.config import ModelTrainingError, PartitionIsolationError
from ml.training.datasets import (
    assert_allowed_regression_features,
    filter_operational_reference_subset,
    load_training_dataset,
)
from ml.training.linear_models import fit_ols_linear_regression
from ml.training.trainer import run_phase3_training

PROCESSED_DIR = Path("data/processed")
PROCESSED_AVAILABLE = (PROCESSED_DIR / "train.csv").is_file() and (
    PROCESSED_DIR / "validation.csv"
).is_file()


def _synthetic_train_df(plant_id: int = 4135001) -> pd.DataFrame:
    rows = []
    # 6 active rows + 2 zero-power rows (1 nighttime, 1 positive-irradiation zero-AC)
    samples = [
        ("2020-05-15 00:00:00", 0.0, 22.0, 22.0, 0.0),
        ("2020-05-15 08:00:00", 0.20, 24.0, 30.0, 220.0),
        ("2020-05-15 09:00:00", 0.40, 26.0, 36.0, 440.0),
        ("2020-05-15 10:00:00", 0.60, 28.0, 42.0, 650.0),
        ("2020-05-15 11:00:00", 0.80, 30.0, 48.0, 860.0),
        ("2020-05-15 12:00:00", 0.90, 31.0, 50.0, 0.0),  # preserved zero-AC daytime row
        ("2020-05-15 13:00:00", 1.00, 32.0, 52.0, 1080.0),
        ("2020-05-15 14:00:00", 0.50, 29.0, 40.0, 530.0),
    ]
    for ts, irr, amb, mod, ac in samples:
        for inv in ("INV_1", "INV_2"):
            rows.append(
                {
                    "DATE_TIME": ts,
                    "PLANT_ID": plant_id,
                    "INVERTER_ID": inv,
                    "WEATHER_SOURCE_KEY": "WX_1",
                    "DC_POWER": ac * 1.02,
                    "AC_POWER": ac,
                    "DAILY_YIELD": 100.0,
                    "TOTAL_YIELD": 1000.0,
                    "AMBIENT_TEMPERATURE": amb,
                    "MODULE_TEMPERATURE": mod,
                    "IRRADIATION": irr,
                    "SPLIT": "train",
                }
            )
    return pd.DataFrame(rows)


def test_feature_allowlist_and_leakage_rejection() -> None:
    """Only approved feature allowlists are permitted; target/diagnostic features raise."""
    assert_allowed_regression_features(SIMPLE_REGRESSION_FEATURES)
    assert_allowed_regression_features(MULTIPLE_REGRESSION_FEATURES)

    for bad in (
        ("DC_POWER",),
        ("DAILY_YIELD",),
        ("TOTAL_YIELD",),
        ("AC_POWER",),
        ("IRRADIATION", "DC_POWER"),
        ("IRRADIATION", "IS_DAYTIME_ZERO_AC"),
    ):
        with pytest.raises(ModelTrainingError):
            assert_allowed_regression_features(bad)


def test_test_partition_access_forbidden_in_training(tmp_path: Path) -> None:
    """Loading test.csv, merged CSVs, or any file containing SPLIT=='test' must fail."""
    df = _synthetic_train_df()
    test_named = tmp_path / "test.csv"
    df.to_csv(test_named, index=False)
    with pytest.raises(PartitionIsolationError):
        load_training_dataset(test_named)

    merged_named = tmp_path / "solar_merged_all.csv"
    df.to_csv(merged_named, index=False)
    with pytest.raises(PartitionIsolationError):
        load_training_dataset(merged_named)

    leaked_split_df = df.copy()
    leaked_split_df.loc[0, "SPLIT"] = "test"
    train_named = tmp_path / "train.csv"
    leaked_split_df.to_csv(train_named, index=False)
    with pytest.raises(PartitionIsolationError):
        load_training_dataset(train_named)


def test_training_schema_and_non_finite_validation(tmp_path: Path) -> None:
    """Missing columns or NaN/inf inside train.csv must fail validation."""
    df = _synthetic_train_df()
    bad_col_path = tmp_path / "train.csv"
    df.drop(columns=["IRRADIATION"]).to_csv(bad_col_path, index=False)
    with pytest.raises(ModelTrainingError, match="missing required"):
        load_training_dataset(bad_col_path)

    df_inf = df.copy()
    df_inf.loc[0, "IRRADIATION"] = np.inf
    df_inf.to_csv(bad_col_path, index=False)
    with pytest.raises(ModelTrainingError, match="non-finite"):
        load_training_dataset(bad_col_path)


def test_known_coefficient_synthetic_ols_recovery() -> None:
    """Verify exact OLS coefficient recovery on noise-free synthetic SLR & MLR data."""
    rng = np.random.default_rng(123)
    n = 120
    irr = rng.uniform(0.05, 1.0, size=n)
    amb = rng.uniform(20.0, 35.0, size=n)
    mod = amb + 18.0 * irr + rng.normal(0.0, 1.5, size=n)

    df_slr = pd.DataFrame({"IRRADIATION": irr, "AC_POWER": 5.0 + 1000.0 * irr})
    res_slr = fit_ols_linear_regression(df_slr, SIMPLE_REGRESSION_FEATURES)
    assert res_slr["intercept"] == pytest.approx(5.0, abs=1e-9)
    assert res_slr["coefficients"]["IRRADIATION"] == pytest.approx(1000.0, abs=1e-9)

    y_mlr = 10.0 + 900.0 * irr - 2.0 * amb + 3.0 * mod
    df_mlr = pd.DataFrame(
        {
            "IRRADIATION": irr,
            "AMBIENT_TEMPERATURE": amb,
            "MODULE_TEMPERATURE": mod,
            "AC_POWER": y_mlr,
        }
    )
    res_mlr = fit_ols_linear_regression(df_mlr, MULTIPLE_REGRESSION_FEATURES)
    assert res_mlr["intercept"] == pytest.approx(10.0, abs=1e-7)
    assert res_mlr["coefficients"]["IRRADIATION"] == pytest.approx(900.0, abs=1e-7)
    assert res_mlr["coefficients"]["AMBIENT_TEMPERATURE"] == pytest.approx(-2.0, abs=1e-7)
    assert res_mlr["coefficients"]["MODULE_TEMPERATURE"] == pytest.approx(3.0, abs=1e-7)


def test_baseline_and_operational_reference_filtering_and_determinism(tmp_path: Path) -> None:
    """Verify training-only baselines, op-ref filtering, zero-AC retention, and determinism."""
    df_p1 = _synthetic_train_df(plant_id=4135001)
    df_p2 = _synthetic_train_df(plant_id=4136001)
    train_df = pd.concat([df_p1, df_p2], ignore_index=True)

    # Operational-reference subset excludes night & zero-AC rows
    op_ref = filter_operational_reference_subset(df_p1)
    assert len(op_ref) == 12  # 6 positive active timestamps x 2 inverters
    assert (op_ref["AC_POWER"] > 0.0).all()
    assert (op_ref["IRRADIATION"] >= 0.01).all()

    # Baseline strictly uses training y
    baseline = ConstantPowerBaseline(strategy="mean").fit(
        df_p1[["IRRADIATION"]], df_p1["AC_POWER"]
    )
    assert baseline.constant_value_ == pytest.approx(float(df_p1["AC_POWER"].mean()))

    # Run full training twice on shuffled training rows (hash verification off for synthetic dir)
    run1_proc = tmp_path / "p1"
    run2_proc = tmp_path / "p2"
    run1_proc.mkdir()
    run2_proc.mkdir()
    train_df.to_csv(run1_proc / "train.csv", index=False)
    train_df.sample(frac=1.0, random_state=42).to_csv(run2_proc / "train.csv", index=False)

    res1 = run_phase3_training(
        processed_dir=run1_proc,
        models_dir=tmp_path / "m1",
        reports_dir=tmp_path / "r1",
        verify_hashes=False,
    )
    res2 = run_phase3_training(
        processed_dir=run2_proc,
        models_dir=tmp_path / "m2",
        reports_dir=tmp_path / "r2",
        verify_hashes=False,
    )

    assert len(res1["registry"]) == 12
    # Primary observed models preserve all 16 rows per plant (including zero-AC rows)
    assert res1["registry"]["M1_plant_1_slr_observed"]["train_row_count"] == 16
    assert res1["registry"]["M1_plant_1_slr_observed"]["train_zero_ac_count"] == 4
    # Operational reference excludes zero-AC rows (12 rows)
    assert res1["registry"]["R1_plant_1_slr_operational_ref"]["train_row_count"] == 12
    # Deterministic coefficients across shuffled input order
    for mid in res1["equations"]:
        assert res1["equations"][mid]["intercept"] == pytest.approx(
            res2["equations"][mid]["intercept"], abs=1e-9
        )
        assert res1["equations"][mid]["coefficients"] == pytest.approx(
            res2["equations"][mid]["coefficients"], abs=1e-9
        )


@pytest.mark.skipif(not PROCESSED_AVAILABLE, reason="Processed Phase 2 CSVs not present")
def test_real_training_populations_match_phase2_counts(tmp_path: Path) -> None:
    """Verify exact Phase 3 training population counts on real train.csv without touching test."""
    res = run_phase3_training(
        processed_dir=PROCESSED_DIR,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        raw_dir=Path("data/raw"),
        phase2_manifest_path=Path("reports/preprocessing_manifest.json"),
        verify_hashes=True,
    )
    pops = res["training_manifest"]["training_populations"]
    assert pops["plant_4135001"]["observed_generation_rows"] == 47698
    assert pops["plant_4135001"]["operational_reference_rows"] == 25117
    assert pops["plant_4136001"]["observed_generation_rows"] == 46578
    assert pops["plant_4136001"]["operational_reference_rows"] == 21028
