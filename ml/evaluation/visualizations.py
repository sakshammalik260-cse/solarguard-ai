"""Publication-quality scientific visualizations for Phase 3 validation & diagnostics."""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.training.config import PLANT_IDS, PLANT_LABELS

COLORS = {
    "train": "#38BDF8",
    "validation": "#FFB020",
    "p1": "#FFB020",
    "p2": "#38BDF8",
    "green": "#22C55E",
    "red": "#EF4444",
    "slate": "#94A3B8",
}


def _configure_style() -> None:
    """Apply consistent high-contrast scientific plotting theme."""
    sns.set_theme(style="darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1117",
            "axes.facecolor": "#101820",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#F5F7FA",
            "axes.titlecolor": "#F5F7FA",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "grid.color": "#1E293B",
            "text.color": "#F5F7FA",
            "legend.facecolor": "#15202B",
            "legend.edgecolor": "#334155",
            "savefig.facecolor": "#0B1117",
            "savefig.dpi": 160,
        }
    )


def _save(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.as_posix())


def _plot_slr_fit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    plant_id: int,
    model_id: str,
    eq_info: dict[str, Any],
    out_path: Path,
) -> str:
    """Plot Simple Linear Regression fitted line with train and validation points."""
    tr = train_df.loc[train_df["PLANT_ID"] == plant_id]
    va = val_df.loc[val_df["PLANT_ID"] == plant_id]
    tr_s = tr.sample(n=min(4000, len(tr)), random_state=42)
    va_s = va.sample(n=min(2500, len(va)), random_state=42)

    intercept = float(eq_info["intercept"])
    slope = float(eq_info["coefficients"]["IRRADIATION"])
    x_line = np.linspace(0.0, float(max(tr["IRRADIATION"].max(), va["IRRADIATION"].max())), 200)
    y_raw = intercept + slope * x_line
    y_clip = np.maximum(0.0, y_raw)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        tr_s["IRRADIATION"],
        tr_s["AC_POWER"],
        s=9,
        alpha=0.28,
        color=COLORS["train"],
        label=f"Training Points (n={len(tr):,}, sampled)",
    )
    ax.scatter(
        va_s["IRRADIATION"],
        va_s["AC_POWER"],
        s=11,
        alpha=0.35,
        color=COLORS["validation"],
        label=f"Validation Points (n={len(va):,}, sampled)",
    )
    ax.plot(x_line, y_raw, color="#94A3B8", linestyle="--", linewidth=1.6, label="Raw OLS Line")
    ax.plot(
        x_line,
        y_clip,
        color=COLORS["green"],
        linewidth=2.2,
        label="Clipped Prediction (max(0, y_hat))",
    )
    ax.axhline(0.0, color="#475569", linewidth=1.0)
    ax.set_title(
        f"{PLANT_LABELS[plant_id]} Simple Linear Regression ({model_id})\n"
        f"Fitted on Training (2020-05-15..2020-06-07) | "
        f"Evaluated on Validation (2020-06-08..2020-06-12)\n"
        f"{eq_info['equation']}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("IRRADIATION (Sensor-Native Units)")
    ax.set_ylabel("AC_POWER (Dataset-Native Units)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out_path)


def _plot_actual_vs_predicted(
    val_pred_df: pd.DataFrame,
    equations: dict[str, Any],
    figures_dir: Path,
) -> str:
    """03: Actual vs predicted AC_POWER for M1-M4 on validation partition (clip_zero)."""
    models = (
        ("M1_plant_1_slr_observed", 4135001, "Plant 1 SLR (M1)"),
        ("M2_plant_1_mlr_observed", 4135001, "Plant 1 MLR (M2)"),
        ("M3_plant_2_slr_observed", 4136001, "Plant 2 SLR (M3)"),
        ("M4_plant_2_mlr_observed", 4136001, "Plant 2 MLR (M4)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        "Actual vs. Predicted AC_POWER Across Primary Observed Models (M1–M4)\n"
        "Validation Partition (2020-06-08 to 2020-06-12) | Policy: clip_zero (max(0, pred))",
        fontsize=12,
        fontweight="bold",
    )

    for ax, (mid, pid, title) in zip(axes.flat, models, strict=True):
        sub = val_pred_df.loc[val_pred_df["PLANT_ID"] == pid]
        col = f"{mid}_clip_zero"
        sample = sub.sample(n=min(4000, len(sub)), random_state=42)
        max_val = float(max(sub["AC_POWER"].max(), sub[col].max())) * 1.03

        ax.scatter(
            sample[col],
            sample["AC_POWER"],
            s=8,
            alpha=0.35,
            color=COLORS["p1"] if pid == 4135001 else COLORS["p2"],
        )
        ax.plot([0, max_val], [0, max_val], color=COLORS["green"], linestyle="--", linewidth=1.6)
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.set_title(f"{title} (b0={equations[mid]['intercept']:.2f})")
        ax.set_xlabel("Predicted AC_POWER (clip_zero, Native Units)")
        ax.set_ylabel("Observed AC_POWER (Native Units)")

    fig.tight_layout()
    return _save(fig, figures_dir / "03_actual_vs_predicted_all_models.png")


def _plot_mae_rmse_comparison(leaderboard: pd.DataFrame, figures_dir: Path) -> str:
    """04: MAE and RMSE comparison across baselines and primary models on validation."""
    sub = leaderboard.loc[
        (leaderboard["policy"] == "clip_zero")
        & (leaderboard["training_objective"].isin(["baseline", "observed_generation"]))
    ].copy()
    sub["short_id"] = sub["model_id"].str.split("_").str[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Validation MAE & Daytime RMSE Comparison (Baselines vs. Observed OLS)\n"
        "Validation Partition | Policy: clip_zero | Dataset-Native Power Units",
        fontsize=12,
        fontweight="bold",
    )

    sns.barplot(
        data=sub,
        x="short_id",
        y="overall_mae",
        hue="plant_label",
        palette={"Plant 1": COLORS["p1"], "Plant 2": COLORS["p2"]},
        ax=axes[0],
    )
    axes[0].set_title("Overall MAE (All Eligible Validation Rows)")
    axes[0].set_xlabel("Predictor ID")
    axes[0].set_ylabel("MAE (Native Power Units)")

    sns.barplot(
        data=sub,
        x="short_id",
        y="daytime_ge_0.01_rmse",
        hue="plant_label",
        palette={"Plant 1": COLORS["p1"], "Plant 2": COLORS["p2"]},
        ax=axes[1],
    )
    axes[1].set_title("Daytime RMSE (IRRADIATION >= 0.01)")
    axes[1].set_xlabel("Predictor ID")
    axes[1].set_ylabel("RMSE (Native Power Units)")

    fig.tight_layout()
    return _save(fig, figures_dir / "04_model_comparison_mae_rmse.png")


def _plot_r2_comparison(metrics_report: dict[str, Any], figures_dir: Path) -> str:
    """05: Validation R² comparison across all four evaluation populations (clip_zero)."""
    rows: list[dict[str, Any]] = []
    models = metrics_report["models"]
    for mid in (
        "B1_plant_1_mean_baseline",
        "M1_plant_1_slr_observed",
        "M2_plant_1_mlr_observed",
        "B2_plant_2_mean_baseline",
        "M3_plant_2_slr_observed",
        "M4_plant_2_mlr_observed",
    ):
        pol = models[mid]["policies"]["clip_zero"]
        for pop in ("all_eligible", "irr_gt_0", "irr_ge_0.01", "irr_ge_0.05"):
            rows.append(
                {
                    "Model": mid.split("_")[0] + f" ({models[mid]['plant_label']})",
                    "Population": pop,
                    "R2": pol[pop]["r2"],
                }
            )
    df_r2 = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.barplot(data=df_r2, x="Model", y="R2", hue="Population", ax=ax)
    ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=1.1)
    ax.set_title(
        "Validation R² Across Evaluation Populations (Not Classification Accuracy)\n"
        "Validation Partition | Policy: clip_zero",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Coefficient of Determination (R²)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _save(fig, figures_dir / "05_model_comparison_r2.png")


def _plot_regression_coefficients(coeff_df: pd.DataFrame, figures_dir: Path) -> str:
    """06: Raw and standardized OLS coefficients across M1-M4."""
    obs = coeff_df.loc[coeff_df["model_id"].isin([
        "M1_plant_1_slr_observed",
        "M2_plant_1_mlr_observed",
        "M3_plant_2_slr_observed",
        "M4_plant_2_mlr_observed",
    ])].copy()
    obs["Model"] = obs["model_id"].str.split("_").str[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Learned OLS Regression Coefficients (Primary Observed Models M1–M4)\n"
        "Training Partition (2020-05-15 to 2020-06-07) — Associative Slopes, Not Causal",
        fontsize=12,
        fontweight="bold",
    )

    sns.barplot(data=obs, x="feature_name", y="coefficient", hue="Model", ax=axes[0])
    axes[0].axhline(0.0, color="#94A3B8", linewidth=1.0)
    axes[0].set_title("Unstandardized Coefficients (Native Feature Units)")
    axes[0].set_xlabel("Feature")
    axes[0].set_ylabel("OLS Slope Coefficient")
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(data=obs, x="feature_name", y="standardized_coefficient", hue="Model", ax=axes[1])
    axes[1].axhline(0.0, color="#94A3B8", linewidth=1.0)
    axes[1].set_title("Standardized Coefficients (SD Change in AC_POWER per 1 SD)")
    axes[1].set_xlabel("Feature")
    axes[1].set_ylabel("Standardized Coefficient")
    axes[1].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    return _save(fig, figures_dir / "06_regression_coefficients.png")


def _plot_residual_diagnostics_grid(
    val_pred_df: pd.DataFrame,
    kind: str,
    out_path: Path,
) -> str:
    """Plot 2x2 residual panels for M1-M4 on validation data (clip_zero)."""
    models = (
        ("M1_plant_1_slr_observed", 4135001, "Plant 1 SLR (M1)"),
        ("M2_plant_1_mlr_observed", 4135001, "Plant 1 MLR (M2)"),
        ("M3_plant_2_slr_observed", 4136001, "Plant 2 SLR (M3)"),
        ("M4_plant_2_mlr_observed", 4136001, "Plant 2 MLR (M4)"),
    )
    titles = {
        "dist": (
            "Validation Daytime Residual Distributions (Observed - Predicted)\n"
            "Validation Partition (IRRADIATION >= 0.01) | Policy: clip_zero"
        ),
        "pred": (
            "Validation Residuals vs. Predicted AC_POWER (Heteroscedasticity Check)\n"
            "Validation Partition | Policy: clip_zero"
        ),
        "irr": (
            "Validation Residuals vs. IRRADIATION\n"
            "Validation Partition | Policy: clip_zero | Negative = Overprediction"
        ),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(titles[kind], fontsize=12, fontweight="bold")

    for ax, (mid, pid, title) in zip(axes.flat, models, strict=True):
        sub = val_pred_df.loc[val_pred_df["PLANT_ID"] == pid].copy()
        pred_col = f"{mid}_clip_zero"
        sub["RESIDUAL"] = sub["AC_POWER"] - sub[pred_col]
        color = COLORS["p1"] if pid == 4135001 else COLORS["p2"]

        if kind == "dist":
            day = sub.loc[sub["IRRADIATION"] >= 0.01, "RESIDUAL"]
            sns.histplot(day, bins=50, kde=True, color=color, ax=ax)
            ax.axvline(0.0, color=COLORS["green"], linestyle="--", linewidth=1.4, label="Zero")
            ax.axvline(
                float(day.mean()),
                color=COLORS["red"],
                linestyle=":",
                linewidth=1.5,
                label=f"Mean={day.mean():.1f}",
            )
            ax.set_xlabel("Residual (Observed - Predicted, Native Units)")
            ax.set_ylabel("Observation Count")
            ax.legend(fontsize=8)
        elif kind == "pred":
            sample = sub.sample(n=min(4000, len(sub)), random_state=42)
            ax.scatter(sample[pred_col], sample["RESIDUAL"], s=8, alpha=0.35, color=color)
            ax.axhline(0.0, color=COLORS["green"], linestyle="--", linewidth=1.4)
            ax.set_xlabel("Predicted AC_POWER (clip_zero, Native Units)")
            ax.set_ylabel("Residual (Observed - Predicted)")
        else:
            sample = sub.sample(n=min(4000, len(sub)), random_state=42)
            ax.scatter(sample["IRRADIATION"], sample["RESIDUAL"], s=8, alpha=0.35, color=color)
            ax.axhline(0.0, color=COLORS["green"], linestyle="--", linewidth=1.4)
            ax.set_xlabel("IRRADIATION (Sensor-Native Units)")
            ax.set_ylabel("Residual (Observed - Predicted)")

        ax.set_title(title)

    fig.tight_layout()
    return _save(fig, out_path)


def _plot_validation_timelines(val_pred_df: pd.DataFrame, figures_dir: Path) -> str:
    """10: Mean per-inverter observed vs predicted AC_POWER timelines over 5 validation days."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(
        "Validation Generation Timelines: Mean Per-Inverter Output (Not Total Plant Sum)\n"
        "Validation Partition (2020-06-08 to 2020-06-12) | Policy: clip_zero",
        fontsize=12,
        fontweight="bold",
    )

    specs = (
        (
            axes[0],
            4135001,
            "M1_plant_1_slr_observed_clip_zero",
            "M2_plant_1_mlr_observed_clip_zero",
        ),
        (
            axes[1],
            4136001,
            "M3_plant_2_slr_observed_clip_zero",
            "M4_plant_2_mlr_observed_clip_zero",
        ),
    )
    for ax, pid, slr_col, mlr_col in specs:
        sub = val_pred_df.loc[val_pred_df["PLANT_ID"] == pid]
        ts_mean = sub.groupby("DATE_TIME")[["AC_POWER", slr_col, mlr_col]].mean()
        ax.plot(
            ts_mean.index,
            ts_mean["AC_POWER"],
            color="#F5F7FA",
            linewidth=1.7,
            label="Observed Mean Inverter AC_POWER",
        )
        ax.plot(
            ts_mean.index,
            ts_mean[slr_col],
            color=COLORS["p1"],
            linestyle="--",
            linewidth=1.3,
            label="Predicted SLR (clip_zero)",
        )
        ax.plot(
            ts_mean.index,
            ts_mean[mlr_col],
            color=COLORS["green"],
            linestyle=":",
            linewidth=1.5,
            label="Predicted MLR (clip_zero)",
        )
        ax.set_title(f"{PLANT_LABELS[pid]} — Timestamp Mean Across Active Inverters")
        ax.set_ylabel("Mean Inverter AC_POWER (Native Units)")
        ax.legend(fontsize=8.5, loc="upper right")

    axes[1].set_xlabel("Timestamp (Validation Window)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return _save(fig, figures_dir / "10_validation_generation_timelines.png")


def _plot_inverter_errors(residual_summary: dict[str, Any], figures_dir: Path) -> str:
    """11: Per-inverter daytime RMSE across all 22 inverters per plant."""
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharey=True)
    fig.suptitle(
        "Individual Inverter Daytime RMSE (IRRADIATION >= 0.01)\n"
        "Validation Partition | Policy: clip_zero | Dataset-Native Power Units",
        fontsize=12,
        fontweight="bold",
    )

    specs = (
        (axes[0], "M1_plant_1_slr_observed", "M2_plant_1_mlr_observed", 4135001),
        (axes[1], "M3_plant_2_slr_observed", "M4_plant_2_mlr_observed", 4136001),
    )
    for ax, slr_id, mlr_id, pid in specs:
        s_df = pd.DataFrame(residual_summary[slr_id]["by_inverter"])
        m_df = pd.DataFrame(residual_summary[mlr_id]["by_inverter"])
        merged = s_df.merge(m_df, on="inverter_id", suffixes=("_slr", "_mlr")).sort_values(
            "daytime_ge_0.01_rmse_slr"
        )
        x = np.arange(len(merged))
        ax.bar(
            x - 0.18,
            merged["daytime_ge_0.01_rmse_slr"],
            width=0.35,
            color=COLORS["p1"],
            label=slr_id,
        )
        ax.bar(
            x + 0.18,
            merged["daytime_ge_0.01_rmse_mlr"],
            width=0.35,
            color=COLORS["p2"],
            label=mlr_id,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(merged["inverter_id"], rotation=45, fontsize=8)
        ax.set_title(PLANT_LABELS[pid])
        ax.set_ylabel("Daytime RMSE (Native Units)")
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    return _save(fig, figures_dir / "11_inverter_prediction_errors.png")


def _plot_overall_vs_daytime(metrics_report: dict[str, Any], figures_dir: Path) -> str:
    """12: Overall vs daytime population metrics for M1-M4 (clip_zero)."""
    rows: list[dict[str, Any]] = []
    models = metrics_report["models"]
    for mid in (
        "M1_plant_1_slr_observed",
        "M2_plant_1_mlr_observed",
        "M3_plant_2_slr_observed",
        "M4_plant_2_mlr_observed",
    ):
        pol = models[mid]["policies"]["clip_zero"]
        for pop in ("all_eligible", "irr_gt_0", "irr_ge_0.01", "irr_ge_0.05"):
            rows.append(
                {
                    "Model": mid.split("_")[0] + f" ({models[mid]['plant_label']})",
                    "Population": pop,
                    "RMSE": pol[pop]["rmse"],
                    "MAE": pol[pop]["mae"],
                }
            )
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Overall vs. Daytime Validation Performance Across Irradiation Cutoffs\n"
        "Validation Partition | Policy: clip_zero | Dataset-Native Power Units",
        fontsize=12,
        fontweight="bold",
    )
    sns.barplot(data=df, x="Model", y="RMSE", hue="Population", ax=axes[0])
    axes[0].set_title("RMSE Across Evaluation Populations")
    axes[0].tick_params(axis="x", rotation=18)

    sns.barplot(data=df, x="Model", y="MAE", hue="Population", ax=axes[1])
    axes[1].set_title("MAE Across Evaluation Populations")
    axes[1].tick_params(axis="x", rotation=18)

    fig.tight_layout()
    return _save(fig, figures_dir / "12_overall_vs_daytime_performance.png")


def _plot_clipping_comparison(policy_report: dict[str, Any], figures_dir: Path) -> str:
    """13: Negative prediction frequency and raw vs clip_zero RMSE comparison."""
    rows: list[dict[str, Any]] = []
    for mid, info in policy_report["models"].items():
        if mid.startswith(("B", "Z")):
            continue
        short = mid.split("_")[0]
        rows.append(
            {
                "Model": short,
                "Negative_Pct": info["negative_prediction_audit"]["negative_pct"],
                "Raw_Overall_MAE": info["raw_overall"]["mae"],
                "Clip_Overall_MAE": info["clip_zero_overall"]["mae"],
            }
        )
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Negative OLS Predictions & Clipping Policy Impact (raw vs. clip_zero)\n"
        "Validation Partition | Dataset-Native Power Units",
        fontsize=12,
        fontweight="bold",
    )
    sns.barplot(data=df, x="Model", y="Negative_Pct", color=COLORS["red"], ax=axes[0])
    axes[0].set_title("Share of Negative Unrestricted Raw Predictions (%)")
    axes[0].set_ylabel("Negative Predictions (%)")

    melted = df.melt(
        id_vars="Model",
        value_vars=["Raw_Overall_MAE", "Clip_Overall_MAE"],
        var_name="Policy",
        value_name="MAE",
    )
    sns.barplot(data=melted, x="Model", y="MAE", hue="Policy", ax=axes[1])
    axes[1].set_title("Overall Validation MAE: Raw vs. clip_zero")
    axes[1].set_ylabel("MAE (Native Power Units)")

    fig.tight_layout()
    return _save(fig, figures_dir / "13_negative_prediction_clipping.png")


def _plot_operational_reference_comparison(
    metrics_report: dict[str, Any],
    figures_dir: Path,
) -> str:
    """14: Primary observed-generation (M1-M4) vs operational-reference (R1-R4)."""
    rows: list[dict[str, Any]] = []
    models = metrics_report["models"]
    for mid in (
        "M1_plant_1_slr_observed",
        "R1_plant_1_slr_operational_ref",
        "M2_plant_1_mlr_observed",
        "R2_plant_1_mlr_operational_ref",
        "M3_plant_2_slr_observed",
        "R3_plant_2_slr_operational_ref",
        "M4_plant_2_mlr_observed",
        "R4_plant_2_mlr_operational_ref",
    ):
        pol = models[mid]["policies"]["clip_zero"]
        for pop, label in (
            ("all_eligible", "All Eligible"),
            ("irr_ge_0.01", "IRR >= 0.01"),
            ("conditional_active_generation_analysis", "Active Gen (IRR>=0.01 & AC>0)"),
        ):
            rows.append(
                {
                    "Model": mid.split("_")[0],
                    "Population": label,
                    "RMSE": pol[pop]["rmse"],
                }
            )
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    sns.barplot(data=df, x="Model", y="RMSE", hue="Population", ax=ax)
    ax.set_title(
        "Observed-Generation (M1–M4) vs. Operational-Reference (R1–R4) Validation RMSE\n"
        "Validation Partition | Policy: clip_zero | Conditional Subset Has Selection Bias",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel("RMSE (Dataset-Native Power Units)")
    fig.tight_layout()
    return _save(fig, figures_dir / "14_operational_reference_comparison.png")


def _plot_multicollinearity_diagnostics(
    multicollinearity: dict[str, Any],
    figures_dir: Path,
) -> str:
    """15: Training feature correlation and VIF diagnostics per plant."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Training Feature Correlation & Multicollinearity Diagnostics (VIF & Condition Numbers)\n"
        "Training Partition (2020-05-15 to 2020-06-07)",
        fontsize=12,
        fontweight="bold",
    )

    for ax, pid in zip(axes[:2], PLANT_IDS, strict=True):
        info = multicollinearity[f"plant_{pid}"]
        corr_df = pd.DataFrame(info["feature_correlation_matrix"])
        sns.heatmap(corr_df, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        cond_std = info["condition_numbers"]["standardized_design_with_intercept"]
        ax.set_title(f"{PLANT_LABELS[pid]} (Std Cond# w/ Intercept = {cond_std:.2f})")

    vif_rows: list[dict[str, Any]] = []
    for pid in PLANT_IDS:
        info = multicollinearity[f"plant_{pid}"]
        for feat, val in info["variance_inflation_factors"].items():
            vif_rows.append({"Plant": PLANT_LABELS[pid], "Feature": feat, "VIF": val})
    vif_df = pd.DataFrame(vif_rows)
    sns.barplot(
        data=vif_df,
        x="Feature",
        y="VIF",
        hue="Plant",
        palette={"Plant 1": COLORS["p1"], "Plant 2": COLORS["p2"]},
        ax=axes[2],
    )
    axes[2].axhline(10.0, color=COLORS["red"], linestyle="--", linewidth=1.2, label="VIF = 10")
    axes[2].set_title("Variance Inflation Factors (VIF)")
    axes[2].tick_params(axis="x", rotation=18)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    return _save(fig, figures_dir / "15_multicollinearity_diagnostics.png")


def generate_phase3_visualizations(
    processed_dir: Path = Path("data/processed"),
    reports_dir: Path = Path("reports/phase3"),
) -> list[str]:
    """Generate all 15 Phase 3 figures strictly from training and validation artifacts."""
    _configure_style()
    figures_dir = reports_dir / "figures"

    train_df = pd.read_csv(processed_dir / "train.csv", parse_dates=["DATE_TIME"])
    val_pred_df = pd.read_csv(
        reports_dir / "validation_predictions.csv", parse_dates=["DATE_TIME"]
    )
    coeff_df = pd.read_csv(reports_dir / "regression_coefficients.csv")
    leaderboard = pd.read_csv(reports_dir / "model_comparison.csv")

    equations = json.loads((reports_dir / "model_equations.json").read_text(encoding="utf-8"))
    metrics_report = json.loads((reports_dir / "model_metrics.json").read_text(encoding="utf-8"))
    residual_summary = json.loads(
        (reports_dir / "residual_summary.json").read_text(encoding="utf-8")
    )["models"]
    policy_report = json.loads(
        (reports_dir / "prediction_policy_comparison.json").read_text(encoding="utf-8")
    )
    multicollinearity = json.loads(
        (reports_dir / "multicollinearity_diagnostics.json").read_text(encoding="utf-8")
    )

    return [
        _plot_slr_fit(
            train_df,
            val_pred_df,
            4135001,
            "M1_plant_1_slr_observed",
            equations["M1_plant_1_slr_observed"],
            figures_dir / "01_plant1_slr_fitted_line.png",
        ),
        _plot_slr_fit(
            train_df,
            val_pred_df,
            4136001,
            "M3_plant_2_slr_observed",
            equations["M3_plant_2_slr_observed"],
            figures_dir / "02_plant2_slr_fitted_line.png",
        ),
        _plot_actual_vs_predicted(val_pred_df, equations, figures_dir),
        _plot_mae_rmse_comparison(leaderboard, figures_dir),
        _plot_r2_comparison(metrics_report, figures_dir),
        _plot_regression_coefficients(coeff_df, figures_dir),
        _plot_residual_diagnostics_grid(
            val_pred_df, "dist", figures_dir / "07_residual_distributions.png"
        ),
        _plot_residual_diagnostics_grid(
            val_pred_df, "pred", figures_dir / "08_residuals_vs_predicted.png"
        ),
        _plot_residual_diagnostics_grid(
            val_pred_df, "irr", figures_dir / "09_residuals_vs_irradiation.png"
        ),
        _plot_validation_timelines(val_pred_df, figures_dir),
        _plot_inverter_errors(residual_summary, figures_dir),
        _plot_overall_vs_daytime(metrics_report, figures_dir),
        _plot_clipping_comparison(policy_report, figures_dir),
        _plot_operational_reference_comparison(metrics_report, figures_dir),
        _plot_multicollinearity_diagnostics(multicollinearity, figures_dir),
    ]
