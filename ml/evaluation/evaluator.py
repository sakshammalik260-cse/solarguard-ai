"""Validation evaluation, deterministic model selection, and per-inverter feasibility."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.metrics import (
    apply_prediction_policy,
    compute_negative_prediction_audit,
    compute_regression_metrics,
)
from ml.evaluation.residuals import analyze_validation_residuals
from ml.preprocessing.schemas import (
    MULTIPLE_REGRESSION_FEATURES,
    SIMPLE_REGRESSION_FEATURES,
    TARGET_COLUMN,
)
from ml.training.config import (
    DEFAULT_PREDICTION_POLICY,
    EVALUATION_POPULATIONS,
    MODEL_SPECS,
    OPERATIONAL_REF_MIN_IRRADIATION,
    PARSIMONY_TOLERANCE,
    PLANT_IDS,
    PLANT_LABELS,
    ModelTrainingError,
)
from ml.training.datasets import (
    load_training_dataset,
    load_validation_dataset,
    verify_processed_manifest_hashes,
)
from ml.training.linear_models import fit_ols_linear_regression
from ml.training.model_registry import (
    load_verified_model_artifact,
    read_model_registry,
    write_model_registry,
    write_strict_json,
)


def _population_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return boolean masks for all required validation populations."""
    return {
        "all_eligible": pd.Series(True, index=df.index),
        "irr_gt_0": df["IRRADIATION"] > 0.0,
        "irr_ge_0.01": df["IRRADIATION"] >= 0.01,
        "irr_ge_0.05": df["IRRADIATION"] >= 0.05,
    }


def _predict_raw_for_spec(
    estimator: Any,
    feature_names: tuple[str, ...],
    val_plant_df: pd.DataFrame,
) -> np.ndarray:
    """Generate raw unrestricted predictions for a baseline or OLS estimator."""
    if feature_names:
        x_val = val_plant_df.loc[:, list(feature_names)].to_numpy(dtype=float)
    else:
        x_val = val_plant_df.loc[:, ["IRRADIATION"]].to_numpy(dtype=float)
    return np.asarray(estimator.predict(x_val), dtype=float)


def select_best_plant_model(
    plant_id: int,
    baseline_metrics: dict[str, Any],
    slr_model_id: str,
    slr_metrics: dict[str, Any],
    mlr_model_id: str,
    mlr_metrics: dict[str, Any],
    slr_residual_summary: dict[str, Any],
    mlr_residual_summary: dict[str, Any],
    parsimony_tolerance: float = PARSIMONY_TOLERANCE,
) -> dict[str, Any]:
    """Apply deterministic 4-step validation selection rule for one solar plant."""
    b_overall_mae = baseline_metrics["all_eligible"]["mae"]
    b_day_rmse = baseline_metrics["irr_ge_0.01"]["rmse"]

    candidates = [
        ("SLR", slr_model_id, slr_metrics, slr_residual_summary),
        ("MLR", mlr_model_id, mlr_metrics, mlr_residual_summary),
    ]
    qualification: dict[str, Any] = {}
    qualifying: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []

    for short_name, model_id, metrics, res_sum in candidates:
        cand_mae = metrics["all_eligible"]["mae"]
        cand_day_rmse = metrics["irr_ge_0.01"]["rmse"]
        beats_mae = cand_mae is not None and b_overall_mae is not None and cand_mae < b_overall_mae
        beats_day_rmse = (
            cand_day_rmse is not None and b_day_rmse is not None and cand_day_rmse < b_day_rmse
        )
        qualified = beats_mae and beats_day_rmse
        qualification[model_id] = {
            "family": short_name,
            "overall_mae": cand_mae,
            "daytime_ge_0.01_rmse": cand_day_rmse,
            "beats_baseline_overall_mae": beats_mae,
            "beats_baseline_daytime_rmse": beats_day_rmse,
            "qualified": qualified,
            "daytime_mean_signed_residual": res_sum["daytime_ge_0.01_distribution"]["mean"],
            "overall_mean_signed_residual": res_sum["overall_distribution"]["mean"],
        }
        if qualified:
            qualifying.append((short_name, model_id, metrics, res_sum))

    if not qualifying:
        return {
            "plant_id": plant_id,
            "plant_label": PLANT_LABELS[plant_id],
            "status": "no_qualifying_model",
            "selected_model_id": None,
            "policy": DEFAULT_PREDICTION_POLICY,
            "parsimony_tolerance": parsimony_tolerance,
            "baseline_reference": {
                "overall_mae": b_overall_mae,
                "daytime_ge_0.01_rmse": b_day_rmse,
            },
            "candidate_checks": qualification,
            "rationale": (
                "Neither SLR nor MLR outperformed the training-mean baseline on both "
                "overall MAE and daytime (IRRADIATION >= 0.01) RMSE."
            ),
        }

    if len(qualifying) == 1:
        _, chosen_id, chosen_metrics, chosen_res = qualifying[0]
        reason = (
            f"Only {chosen_id} satisfied Step 1 baseline qualification on both "
            "overall MAE and daytime (IRRADIATION >= 0.01) RMSE."
        )
    else:
        slr_day = float(slr_metrics["irr_ge_0.01"]["rmse"])
        mlr_day = float(mlr_metrics["irr_ge_0.01"]["rmse"])
        slr_mae = float(slr_metrics["all_eligible"]["mae"])
        mlr_mae = float(mlr_metrics["all_eligible"]["mae"])

        day_rel_diff = (slr_day - mlr_day) / mlr_day if mlr_day > 0 else float("inf")
        mae_rel_diff = (slr_mae - mlr_mae) / mlr_mae if mlr_mae > 0 else float("inf")

        if day_rel_diff <= parsimony_tolerance and mae_rel_diff <= parsimony_tolerance:
            chosen_id = slr_model_id
            chosen_metrics = slr_metrics
            chosen_res = slr_residual_summary
            reason = (
                f"Both SLR ({slr_model_id}) and MLR ({mlr_model_id}) beat the baseline. "
                f"SLR daytime RMSE diff ({day_rel_diff:.4%}) and overall MAE diff "
                f"({mae_rel_diff:.4%}) are both within the {parsimony_tolerance:.1%} parsimony "
                "tolerance, so Simple Linear Regression is selected for stability and simplicity."
            )
        else:
            # Lower daytime RMSE wins; tie-breaker is overall MAE
            if (mlr_day, mlr_mae) < (slr_day, slr_mae):
                chosen_id = mlr_model_id
                chosen_metrics = mlr_metrics
                chosen_res = mlr_residual_summary
                reason = (
                    f"MLR ({mlr_model_id}) achieved lower daytime RMSE ({mlr_day:.4f} vs "
                    f"{slr_day:.4f}) outside the {parsimony_tolerance:.1%} parsimony band."
                )
            else:
                chosen_id = slr_model_id
                chosen_metrics = slr_metrics
                chosen_res = slr_residual_summary
                reason = (
                    f"SLR ({slr_model_id}) achieved lower daytime RMSE than MLR "
                    f"({slr_day:.4f} vs {mlr_day:.4f}); overall MAE was "
                    f"{slr_mae:.4f} vs {mlr_mae:.4f}."
                )

    inv_rmses = [
        item["daytime_ge_0.01_rmse"]
        for item in chosen_res["by_inverter"]
        if item["daytime_ge_0.01_rmse"] is not None
    ]
    limitations_flagged: list[str] = [
        "Selection uses 5 validation days (2020-06-08 to 2020-06-12), which does not establish "
        "multi-season generalization."
    ]
    if plant_id == 4136001:
        limitations_flagged.append(
            "Plant 2 validation contains ~9.15% zero-AC observations at IRRADIATION >= 0.01, "
            "producing elevated daytime RMSE and severe negative residuals on zero-output rows."
        )

    return {
        "plant_id": plant_id,
        "plant_label": PLANT_LABELS[plant_id],
        "status": "selected",
        "selected_model_id": chosen_id,
        "policy": DEFAULT_PREDICTION_POLICY,
        "parsimony_tolerance": parsimony_tolerance,
        "baseline_reference": {
            "overall_mae": b_overall_mae,
            "daytime_ge_0.01_rmse": b_day_rmse,
        },
        "candidate_checks": qualification,
        "selected_metrics_summary": {
            "overall_mae": chosen_metrics["all_eligible"].get("mae"),
            "overall_rmse": chosen_metrics["all_eligible"].get("rmse"),
            "overall_r2": chosen_metrics["all_eligible"].get("r2"),
            "daytime_ge_0.01_mae": chosen_metrics["irr_ge_0.01"].get("mae"),
            "daytime_ge_0.01_rmse": chosen_metrics["irr_ge_0.01"].get("rmse"),
            "daytime_ge_0.01_r2": chosen_metrics["irr_ge_0.01"].get("r2"),
            "daytime_mean_signed_residual": chosen_res["daytime_ge_0.01_distribution"]["mean"],
            "inverter_daytime_rmse_min": min(inv_rmses) if inv_rmses else None,
            "inverter_daytime_rmse_max": max(inv_rmses) if inv_rmses else None,
        },
        "limitations_flagged": limitations_flagged,
        "rationale": reason,
    }


def run_per_inverter_feasibility(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    plant_predictions_by_model: dict[str, np.ndarray],
    selected_or_default_models: dict[int, str],
) -> dict[str, Any]:
    """Evaluate supplementary per-inverter SLR/MLR models vs plant-level models."""
    plants_report: dict[str, Any] = {}

    for pid in PLANT_IDS:
        plant_train = train_df.loc[train_df["PLANT_ID"] == pid]
        plant_val = val_df.loc[val_df["PLANT_ID"] == pid].reset_index(drop=True)
        plant_ref_model_id = selected_or_default_models[pid]
        plant_val_preds = plant_predictions_by_model[plant_ref_model_id]
        max_train_ts = int(plant_train["DATE_TIME"].nunique())

        slr_inv_preds = np.zeros(len(plant_val), dtype=float)
        mlr_inv_preds = np.zeros(len(plant_val), dtype=float)
        per_inverter_rows: list[dict[str, Any]] = []

        for inv_id, inv_val_grp in plant_val.groupby("INVERTER_ID", sort=True):
            inv_train = plant_train.loc[plant_train["INVERTER_ID"] == inv_id]
            inv_idx = inv_val_grp.index.to_numpy()
            y_val_inv = inv_val_grp[TARGET_COLUMN].to_numpy(dtype=float)
            day_mask = (inv_val_grp["IRRADIATION"] >= OPERATIONAL_REF_MIN_IRRADIATION).to_numpy()

            slr_fit = fit_ols_linear_regression(inv_train, SIMPLE_REGRESSION_FEATURES)
            mlr_fit = fit_ols_linear_regression(inv_train, MULTIPLE_REGRESSION_FEATURES)

            slr_pred = apply_prediction_policy(
                slr_fit["estimator"].predict(
                    inv_val_grp.loc[:, list(SIMPLE_REGRESSION_FEATURES)].to_numpy(dtype=float)
                ),
                DEFAULT_PREDICTION_POLICY,
            )
            mlr_pred = apply_prediction_policy(
                mlr_fit["estimator"].predict(
                    inv_val_grp.loc[:, list(MULTIPLE_REGRESSION_FEATURES)].to_numpy(dtype=float)
                ),
                DEFAULT_PREDICTION_POLICY,
            )

            slr_inv_preds[inv_idx] = slr_pred
            mlr_inv_preds[inv_idx] = mlr_pred
            plant_pred_inv = plant_val_preds[inv_idx]

            plant_overall = compute_regression_metrics(y_val_inv, plant_pred_inv)
            plant_day = compute_regression_metrics(y_val_inv[day_mask], plant_pred_inv[day_mask])
            slr_overall = compute_regression_metrics(y_val_inv, slr_pred)
            slr_day = compute_regression_metrics(y_val_inv[day_mask], slr_pred[day_mask])
            mlr_overall = compute_regression_metrics(y_val_inv, mlr_pred)
            mlr_day = compute_regression_metrics(y_val_inv[day_mask], mlr_pred[day_mask])

            slr_day_imp = float(plant_day["rmse"] - slr_day["rmse"])
            mlr_day_imp = float(plant_day["rmse"] - mlr_day["rmse"])

            per_inverter_rows.append(
                {
                    "inverter_id": str(inv_id),
                    "train_rows": int(inv_train.shape[0]),
                    "train_coverage_pct_of_plant_timestamps": round(
                        (int(inv_train.shape[0]) / max_train_ts) * 100.0, 4
                    ),
                    "val_rows": int(inv_val_grp.shape[0]),
                    "slr_intercept": slr_fit["intercept"],
                    "slr_coefficients": slr_fit["coefficients"],
                    "mlr_intercept": mlr_fit["intercept"],
                    "mlr_coefficients": mlr_fit["coefficients"],
                    "plant_model_id": plant_ref_model_id,
                    "plant_overall_rmse": plant_overall["rmse"],
                    "plant_daytime_rmse": plant_day["rmse"],
                    "inv_slr_overall_rmse": slr_overall["rmse"],
                    "inv_slr_daytime_rmse": slr_day["rmse"],
                    "inv_mlr_overall_rmse": mlr_overall["rmse"],
                    "inv_mlr_daytime_rmse": mlr_day["rmse"],
                    "slr_daytime_rmse_improvement": slr_day_imp,
                    "mlr_daytime_rmse_improvement": mlr_day_imp,
                }
            )

        y_val_all = plant_val[TARGET_COLUMN].to_numpy(dtype=float)
        day_all_mask = (plant_val["IRRADIATION"] >= OPERATIONAL_REF_MIN_IRRADIATION).to_numpy()

        pooled_plant_day = compute_regression_metrics(
            y_val_all[day_all_mask], plant_val_preds[day_all_mask]
        )
        pooled_slr_day = compute_regression_metrics(
            y_val_all[day_all_mask], slr_inv_preds[day_all_mask]
        )
        pooled_mlr_day = compute_regression_metrics(
            y_val_all[day_all_mask], mlr_inv_preds[day_all_mask]
        )

        slr_imps = [r["slr_daytime_rmse_improvement"] for r in per_inverter_rows]
        mlr_imps = [r["mlr_daytime_rmse_improvement"] for r in per_inverter_rows]

        plants_report[f"plant_{pid}"] = {
            "plant_id": pid,
            "plant_label": PLANT_LABELS[pid],
            "reference_plant_model_id": plant_ref_model_id,
            "policy": DEFAULT_PREDICTION_POLICY,
            "production_artifacts_serialized": False,
            "inverter_count": len(per_inverter_rows),
            "slr_inverters_benefiting_count": int(sum(1 for x in slr_imps if x > 0.0)),
            "mlr_inverters_benefiting_count": int(sum(1 for x in mlr_imps if x > 0.0)),
            "slr_median_daytime_rmse_improvement": float(np.median(slr_imps)),
            "mlr_median_daytime_rmse_improvement": float(np.median(mlr_imps)),
            "pooled_observation_weighted_daytime_rmse": {
                "plant_model": pooled_plant_day["rmse"],
                "per_inverter_slr": pooled_slr_day["rmse"],
                "per_inverter_mlr": pooled_mlr_day["rmse"],
            },
            "unweighted_mean_inverter_daytime_rmse": {
                "plant_model": float(np.mean([r["plant_daytime_rmse"] for r in per_inverter_rows])),
                "per_inverter_slr": float(
                    np.mean([r["inv_slr_daytime_rmse"] for r in per_inverter_rows])
                ),
                "per_inverter_mlr": float(
                    np.mean([r["inv_mlr_daytime_rmse"] for r in per_inverter_rows])
                ),
            },
            "inverters": per_inverter_rows,
        }

    return {
        "experiment": "supplementary_per_inverter_feasibility",
        "evaluation_partition": "validation",
        "daytime_population": "IRRADIATION >= 0.01",
        "assumes_equal_inverter_capacity": False,
        "plants": plants_report,
    }


def run_phase3_evaluation(
    processed_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models/phase3"),
    reports_dir: Path = Path("reports/phase3"),
    phase2_manifest_path: Path = Path("reports/preprocessing_manifest.json"),
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Evaluate all 12 serialized predictors on validation.csv and select plant models."""
    if verify_hashes:
        verify_processed_manifest_hashes(processed_dir, phase2_manifest_path)

    train_df = load_training_dataset(processed_dir / "train.csv")
    val_df = load_validation_dataset(processed_dir / "validation.csv")
    registry_path = models_dir / "model_registry.json"
    registry = read_model_registry(registry_path)

    metrics_by_model: dict[str, Any] = {}
    policy_comparison: dict[str, Any] = {}
    residual_summaries: dict[str, Any] = {}
    leaderboard_rows: list[dict[str, Any]] = []
    val_clipped_preds_by_model: dict[str, np.ndarray] = {}

    # Prepare validation_predictions.csv base table (validation rows only)
    val_pred_df = val_df.loc[
        :,
        [
            "DATE_TIME",
            "PLANT_ID",
            "INVERTER_ID",
            "IRRADIATION",
            "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE",
            "AC_POWER",
            "SPLIT",
        ],
    ].copy()

    for spec in MODEL_SPECS:
        estimator, entry = load_verified_model_artifact(spec.model_id, models_dir, registry_path)
        plant_mask = val_df["PLANT_ID"] == spec.plant_id
        plant_val = val_df.loc[plant_mask].reset_index(drop=True)
        y_true = plant_val[TARGET_COLUMN].to_numpy(dtype=float)

        y_raw = _predict_raw_for_spec(estimator, spec.feature_names, plant_val)
        y_clip = apply_prediction_policy(y_raw, "clip_zero")
        val_clipped_preds_by_model[spec.model_id] = y_clip

        # Store predictions in consolidated validation_predictions table for that plant's rows
        val_pred_df.loc[plant_mask, f"{spec.model_id}_raw"] = y_raw
        val_pred_df.loc[plant_mask, f"{spec.model_id}_clip_zero"] = y_clip

        masks = _population_masks(plant_val)
        policies_eval: dict[str, dict[str, Any]] = {}
        for policy in ("raw", "clip_zero"):
            y_pol = y_raw if policy == "raw" else y_clip
            pop_metrics: dict[str, Any] = {}
            for pop_key, _ in EVALUATION_POPULATIONS:
                m = masks[pop_key].to_numpy()
                pop_metrics[pop_key] = compute_regression_metrics(y_true[m], y_pol[m])

            # Conditional active-generation validation (explicitly labeled, never primary)
            active_mask = (
                (plant_val["IRRADIATION"] >= OPERATIONAL_REF_MIN_IRRADIATION)
                & (plant_val[TARGET_COLUMN] > 0.0)
            ).to_numpy()
            pop_metrics["conditional_active_generation_analysis"] = compute_regression_metrics(
                y_true[active_mask], y_pol[active_mask]
            )
            policies_eval[policy] = pop_metrics

        neg_audit = compute_negative_prediction_audit(
            y_raw, plant_val["IRRADIATION"].to_numpy(dtype=float)
        )

        # Store metrics and update registry entry
        metrics_by_model[spec.model_id] = {
            "model_id": spec.model_id,
            "plant_id": spec.plant_id,
            "plant_label": PLANT_LABELS[spec.plant_id],
            "model_type": spec.model_type,
            "training_objective": spec.training_objective,
            "feature_names": list(spec.feature_names),
            "default_policy": entry["post_processing_policy"],
            "policies": policies_eval,
            "negative_prediction_audit": neg_audit,
        }

        policy_comparison[spec.model_id] = {
            "plant_id": spec.plant_id,
            "training_objective": spec.training_objective,
            "negative_prediction_audit": neg_audit,
            "raw_overall": policies_eval["raw"]["all_eligible"],
            "clip_zero_overall": policies_eval["clip_zero"]["all_eligible"],
            "raw_daytime_ge_0.01": policies_eval["raw"]["irr_ge_0.01"],
            "clip_zero_daytime_ge_0.01": policies_eval["clip_zero"]["irr_ge_0.01"],
        }

        # Populate registry validation_metrics using clip_zero (and raw summary)
        registry["models"][spec.model_id]["validation_metrics"] = {
            "clip_zero": policies_eval["clip_zero"],
            "raw": policies_eval["raw"],
        }

        # Residual analysis under clip_zero (plus raw for observed models)
        res_summary = analyze_validation_residuals(
            val_plant_df=plant_val,
            y_pred_raw=y_raw,
            y_pred_applied=y_clip,
            model_id=spec.model_id,
            policy="clip_zero",
        )
        residual_summaries[spec.model_id] = res_summary

        # Leaderboard rows across both policies
        for policy in ("clip_zero", "raw"):
            ov = policies_eval[policy]["all_eligible"]
            dy = policies_eval[policy]["irr_ge_0.01"]
            gt0 = policies_eval[policy]["irr_gt_0"]
            ge05 = policies_eval[policy]["irr_ge_0.05"]
            cond = policies_eval[policy]["conditional_active_generation_analysis"]
            leaderboard_rows.append(
                {
                    "model_id": spec.model_id,
                    "plant_id": spec.plant_id,
                    "plant_label": PLANT_LABELS[spec.plant_id],
                    "model_type": spec.model_type,
                    "training_objective": spec.training_objective,
                    "policy": policy,
                    "overall_n": ov["sample_count"],
                    "overall_mae": ov["mae"],
                    "overall_rmse": ov["rmse"],
                    "overall_r2": ov["r2"],
                    "overall_signed_residual": ov["mean_signed_residual"],
                    "irr_gt_0_rmse": gt0["rmse"],
                    "irr_gt_0_r2": gt0["r2"],
                    "daytime_ge_0.01_n": dy["sample_count"],
                    "daytime_ge_0.01_mae": dy["mae"],
                    "daytime_ge_0.01_rmse": dy["rmse"],
                    "daytime_ge_0.01_r2": dy["r2"],
                    "daytime_ge_0.01_signed_residual": dy["mean_signed_residual"],
                    "irr_ge_0.05_rmse": ge05["rmse"],
                    "conditional_active_gen_rmse": cond["rmse"],
                    "negative_raw_pred_count": neg_audit["negative_count"],
                }
            )

    # Deterministic model selection per plant (observed models vs mean baseline, clip_zero)
    plant_1_selection = select_best_plant_model(
        plant_id=4135001,
        baseline_metrics=metrics_by_model["B1_plant_1_mean_baseline"]["policies"]["clip_zero"],
        slr_model_id="M1_plant_1_slr_observed",
        slr_metrics=metrics_by_model["M1_plant_1_slr_observed"]["policies"]["clip_zero"],
        mlr_model_id="M2_plant_1_mlr_observed",
        mlr_metrics=metrics_by_model["M2_plant_1_mlr_observed"]["policies"]["clip_zero"],
        slr_residual_summary=residual_summaries["M1_plant_1_slr_observed"],
        mlr_residual_summary=residual_summaries["M2_plant_1_mlr_observed"],
    )
    plant_2_selection = select_best_plant_model(
        plant_id=4136001,
        baseline_metrics=metrics_by_model["B2_plant_2_mean_baseline"]["policies"]["clip_zero"],
        slr_model_id="M3_plant_2_slr_observed",
        slr_metrics=metrics_by_model["M3_plant_2_slr_observed"]["policies"]["clip_zero"],
        mlr_model_id="M4_plant_2_mlr_observed",
        mlr_metrics=metrics_by_model["M4_plant_2_mlr_observed"]["policies"]["clip_zero"],
        slr_residual_summary=residual_summaries["M3_plant_2_slr_observed"],
        mlr_residual_summary=residual_summaries["M4_plant_2_mlr_observed"],
    )
    model_selection_report = {
        "evaluation_partition": "validation",
        "validation_date_range": {
            "start": val_df["DATE_TIME"].min().strftime("%Y-%m-%d %H:%M:%S"),
            "end": val_df["DATE_TIME"].max().strftime("%Y-%m-%d %H:%M:%S"),
        },
        "selection_policy": DEFAULT_PREDICTION_POLICY,
        "parsimony_tolerance": PARSIMONY_TOLERANCE,
        "operational_reference_excluded_from_primary_selection": True,
        "plants": {
            "plant_4135001": plant_1_selection,
            "plant_4136001": plant_2_selection,
        },
    }

    selected_or_fallback = {
        4135001: plant_1_selection["selected_model_id"] or "M1_plant_1_slr_observed",
        4136001: plant_2_selection["selected_model_id"] or "M3_plant_2_slr_observed",
    }
    per_inverter_report = run_per_inverter_feasibility(
        train_df=train_df,
        val_df=val_df,
        plant_predictions_by_model=val_clipped_preds_by_model,
        selected_or_default_models=selected_or_fallback,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    write_model_registry(registry["models"], registry_path)
    write_strict_json(
        {
            "evaluation_partition": "validation",
            "test_partition_accessed": False,
            "models": metrics_by_model,
        },
        reports_dir / "model_metrics.json",
    )
    write_strict_json(
        {
            "evaluation_partition": "validation",
            "models": policy_comparison,
        },
        reports_dir / "prediction_policy_comparison.json",
    )
    write_strict_json(
        {
            "evaluation_partition": "validation",
            "models": residual_summaries,
        },
        reports_dir / "residual_summary.json",
    )
    write_strict_json(model_selection_report, reports_dir / "model_selection.json")
    write_strict_json(per_inverter_report, reports_dir / "per_inverter_feasibility.json")

    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(
        ["plant_id", "policy", "daytime_ge_0.01_rmse"]
    )
    leaderboard_df.to_csv(reports_dir / "model_comparison.csv", index=False, lineterminator="\n")

    val_pred_out = val_pred_df.sort_values(["PLANT_ID", "DATE_TIME", "INVERTER_ID"]).copy()
    val_pred_out["DATE_TIME"] = val_pred_out["DATE_TIME"].dt.strftime("%Y-%m-%d %H:%M:%S")
    val_pred_out.to_csv(
        reports_dir / "validation_predictions.csv", index=False, lineterminator="\n"
    )

    return {
        "model_metrics": metrics_by_model,
        "policy_comparison": policy_comparison,
        "residual_summary": residual_summaries,
        "model_selection": model_selection_report,
        "per_inverter_feasibility": per_inverter_report,
        "leaderboard": leaderboard_df,
    }


def assert_test_partition_untouched_in_phase3(path: Path) -> None:
    """Helper check confirming reserved test partition cannot be loaded by Phase 3."""
    if path.name == "test.csv":
        raise ModelTrainingError("Phase 3 evaluation must never load test.csv")
