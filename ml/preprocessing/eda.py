"""Reproducible Exploratory Data Analysis (EDA) figure generator for Phase 2."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.preprocessing.schemas import EXPECTED_CALENDAR_END, EXPECTED_CALENDAR_START

PLANT_LABELS: dict[int, str] = {
    4135001: "Plant 1 (4135001)",
    4136001: "Plant 2 (4136001)",
}

PLANT_COLORS: dict[int, str] = {
    4135001: "#FFB020",
    4136001: "#38BDF8",
}


def _configure_style() -> None:
    """Apply clean, readable dark-slate scientific figure theme."""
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


def _save_fig(fig: plt.Figure, output_path: Path) -> str:
    """Save figure tightly and close handle."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path.as_posix())


def _plot_missing_data_and_temporal_coverage(
    merged_all: pd.DataFrame,
    audit_report: dict[str, Any],
    figures_dir: Path,
) -> str:
    """01: Daily missing plant/weather slots and gap counts across the 34-day window."""
    cal_index = pd.date_range(EXPECTED_CALENDAR_START, EXPECTED_CALENDAR_END, freq="15min")
    cal_dates = pd.Series(cal_index).dt.normalize()
    expected_per_day = cal_dates.value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Missing Plant-Level Slots & Temporal Continuity Gaps\n"
        "Data Partition: Full Calendar Structural Audit (2020-05-15 to 2020-06-17, Counts Only)",
        fontsize=12,
        fontweight="bold",
    )

    missing_summary = audit_report["missing_observation_analysis"]
    ax = axes[0]
    for plant_key, plant_id in (("plant_1", 4135001), ("plant_2", 4136001)):
        sub = merged_all.loc[merged_all["PLANT_ID"] == plant_id]
        present_ts = pd.to_datetime(sub["DATE_TIME"]).drop_duplicates()
        present_per_day = present_ts.dt.normalize().value_counts().reindex(
            expected_per_day.index, fill_value=0
        )
        missing_per_day = expected_per_day - present_per_day
        gen_miss = missing_summary[plant_key]["plant_generation_timestamps"]["missing"]
        wx_miss = missing_summary[plant_key]["weather_sensor_timestamps"]["missing"]
        ax.plot(
            missing_per_day.index,
            missing_per_day.values,
            marker="o",
            markersize=3.5,
            linewidth=1.5,
            color=PLANT_COLORS[plant_id],
            label=f"{PLANT_LABELS[plant_id]} (gen miss={gen_miss}, wx miss={wx_miss})",
        )
    ax.set_title("Daily Missing Matched Plant Timestamps (Out of 96 Slots/Day)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Missing 15-min Slots")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=8)

    ax2 = axes[1]
    gap_df = merged_all.loc[merged_all["CONTINUITY_STATUS"] == "gap_detected"].copy()
    if not gap_df.empty:
        gap_counts = (
            gap_df.groupby(["PLANT_ID", "MISSING_INTERVAL_COUNT"])
            .size()
            .reset_index(name="events")
        )
        gap_counts["Plant"] = gap_counts["PLANT_ID"].map(PLANT_LABELS)
        sns.barplot(
            data=gap_counts,
            x="MISSING_INTERVAL_COUNT",
            y="events",
            hue="Plant",
            palette={PLANT_LABELS[k]: v for k, v in PLANT_COLORS.items()},
            ax=ax2,
        )
    ax2.set_title("Inverter Gap Events by Missing 15-min Interval Count")
    ax2.set_xlabel("Consecutive Missing 15-min Slots Before Next Reading")
    ax2.set_ylabel("Inverter Observation Events")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "01_missing_data_and_temporal_coverage.png")


def _plot_inverter_completeness(
    audit_report: dict[str, Any],
    figures_dir: Path,
) -> str:
    """02: Per-inverter observation completeness against available and expected denominators."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    fig.suptitle(
        "Inverter Observation Completeness Across Both Denominators\n"
        "Data Partition: Full Structural Audit (44 Inverters; Missing != Zero)",
        fontsize=12,
        fontweight="bold",
    )

    for ax, (plant_key, plant_id) in zip(
        axes, (("plant_1", 4135001), ("plant_2", 4136001)), strict=True
    ):
        inv_df = pd.DataFrame(
            audit_report["missing_observation_analysis"][plant_key]["per_inverter_completeness"]
        ).sort_values("coverage_pct_of_expected_calendar_grid")
        y_pos = np.arange(len(inv_df))
        ax.barh(
            y_pos - 0.18,
            inv_df["coverage_pct_of_available_plant_timestamps"],
            height=0.35,
            color="#22C55E",
            label="% of Available Plant Timestamps",
        )
        ax.barh(
            y_pos + 0.18,
            inv_df["coverage_pct_of_expected_calendar_grid"],
            height=0.35,
            color=PLANT_COLORS[plant_id],
            label="% of Expected 3,264-Slot Calendar Grid",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(inv_df["inverter_id"], fontsize=7.5)
        ax.set_xlim(0, 105)
        ax.set_title(PLANT_LABELS[plant_id])
        ax.set_xlabel("Observation Coverage (%)")
        ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "02_inverter_observation_completeness.png")


def _plot_dc_ac_scaling_discrepancy(train_df: pd.DataFrame, figures_dir: Path) -> str:
    """03: Empirical DC_POWER vs AC_POWER scaling discrepancy on training data."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Empirical DC_POWER vs. AC_POWER Scaling Discrepancy (Unscaled Native Units)\n"
        "Data Partition: Training Only (2020-05-15 to 2020-06-07) — Units Unconfirmed",
        fontsize=12,
        fontweight="bold",
    )

    ax = axes[0]
    for plant_id in (4135001, 4136001):
        sub = train_df.loc[train_df["PLANT_ID"] == plant_id]
        sample = sub.sample(n=min(4000, len(sub)), random_state=42)
        ax.scatter(
            sample["AC_POWER"],
            sample["DC_POWER"],
            s=10,
            alpha=0.45,
            color=PLANT_COLORS[plant_id],
            label=PLANT_LABELS[plant_id],
        )
    ax.set_title("DC_POWER vs. AC_POWER (Sampled Training Rows)")
    ax.set_xlabel("AC_POWER (Dataset-Native Units)")
    ax.set_ylabel("DC_POWER (Dataset-Native Units)")
    ax.legend(fontsize=8.5)

    ax2 = axes[1]
    pos = train_df.loc[train_df["AC_POWER"] > 0].copy()
    pos["Plant"] = pos["PLANT_ID"].map(PLANT_LABELS)
    sns.boxplot(
        data=pos,
        x="Plant",
        y="DC_TO_AC_RATIO",
        hue="Plant",
        palette={PLANT_LABELS[k]: v for k, v in PLANT_COLORS.items()},
        legend=False,
        ax=ax2,
    )
    ax2.set_title("Empirical DC_POWER / AC_POWER Ratio (AC_POWER > 0)")
    ax2.set_xlabel("")
    ax2.set_ylabel("DC_POWER / AC_POWER Ratio (~10.22x vs ~1.02x)")

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "03_dc_ac_scaling_discrepancy.png")


def _plot_irradiation_vs_ac_power(train_df: pd.DataFrame, figures_dir: Path) -> str:
    """04: Irradiation vs AC Power highlighting positive-irradiation zero-AC rows."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    fig.suptitle(
        "Solar Irradiation vs. AC Power & Positive-Irradiation Zero-Power Observations\n"
        "Data Partition: Training Only (2020-05-15 to 2020-06-07)",
        fontsize=12,
        fontweight="bold",
    )

    for ax, plant_id in zip(axes, (4135001, 4136001), strict=True):
        sub = train_df.loc[train_df["PLANT_ID"] == plant_id]
        normal = sub.loc[~sub["IS_DAYTIME_ZERO_AC"]]
        zero_day = sub.loc[sub["IS_DAYTIME_ZERO_AC"]]

        normal_sample = normal.sample(n=min(5000, len(normal)), random_state=42)
        ax.scatter(
            normal_sample["IRRADIATION"],
            normal_sample["AC_POWER"],
            s=8,
            alpha=0.35,
            color=PLANT_COLORS[plant_id],
            label=f"Normal / Night Rows (n={len(normal):,})",
        )
        ax.scatter(
            zero_day["IRRADIATION"],
            zero_day["AC_POWER"],
            s=14,
            alpha=0.75,
            color="#EF4444",
            label=f"IRRADIATION > 0 & AC_POWER = 0 (n={len(zero_day):,})",
        )
        ax.set_title(PLANT_LABELS[plant_id])
        ax.set_xlabel("IRRADIATION (Sensor Units)")
        ax.set_ylabel("AC_POWER (Dataset-Native Units)")
        ax.legend(fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "04_irradiation_vs_ac_power.png")


def _plot_temperatures_vs_ac_power(train_df: pd.DataFrame, figures_dir: Path) -> str:
    """05: Ambient and module temperature vs AC power on training partition."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey="row")
    fig.suptitle(
        "Ambient & Module Temperature vs. AC Power\n"
        "Data Partition: Training Only (2020-05-15 to 2020-06-07)",
        fontsize=12,
        fontweight="bold",
    )

    for col_idx, plant_id in enumerate((4135001, 4136001)):
        sub = train_df.loc[train_df["PLANT_ID"] == plant_id].sample(
            n=min(5000, int((train_df["PLANT_ID"] == plant_id).sum())),
            random_state=42,
        )
        ax_amb = axes[0, col_idx]
        ax_amb.scatter(
            sub["AMBIENT_TEMPERATURE"],
            sub["AC_POWER"],
            s=8,
            alpha=0.35,
            color=PLANT_COLORS[plant_id],
        )
        ax_amb.set_title(f"{PLANT_LABELS[plant_id]} — Ambient Temp vs. AC_POWER")
        ax_amb.set_xlabel("AMBIENT_TEMPERATURE (Sensor Units)")
        ax_amb.set_ylabel("AC_POWER (Dataset-Native Units)")

        ax_mod = axes[1, col_idx]
        ax_mod.scatter(
            sub["MODULE_TEMPERATURE"],
            sub["AC_POWER"],
            s=8,
            alpha=0.35,
            color="#22C55E",
        )
        ax_mod.set_title(f"{PLANT_LABELS[plant_id]} — Module Temp vs. AC_POWER")
        ax_mod.set_xlabel("MODULE_TEMPERATURE (Sensor Units)")
        ax_mod.set_ylabel("AC_POWER (Dataset-Native Units)")

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "05_temperatures_vs_ac_power.png")


def _plot_training_correlation_matrices(train_df: pd.DataFrame, figures_dir: Path) -> str:
    """06: Training-only Pearson correlation matrices per plant."""
    cols = [
        "AC_POWER",
        "IRRADIATION",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "TEMP_DELTA",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Plant-Specific Pearson Correlation Matrices\n"
        "Data Partition: Training Only (2020-05-15 to 2020-06-07)",
        fontsize=12,
        fontweight="bold",
    )

    for ax, plant_id in zip(axes, (4135001, 4136001), strict=True):
        corr = train_df.loc[train_df["PLANT_ID"] == plant_id, cols].corr(method="pearson")
        sns.heatmap(
            corr,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            vmin=-1.0,
            vmax=1.0,
            square=True,
            ax=ax,
        )
        ax.set_title(PLANT_LABELS[plant_id])

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "06_training_correlation_matrices.png")


def _plot_hourly_patterns(train_df: pd.DataFrame, figures_dir: Path) -> str:
    """07: Hourly weather (unique plant timestamps) and AC_POWER patterns on training set."""
    wx_unique = train_df.drop_duplicates(subset=["PLANT_ID", "DATE_TIME"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    fig.suptitle(
        "Hourly Weather & Generation Profiles\n"
        "Data Partition: Training Only (Weather from Unique Matched Plant Timestamps; "
        "Power from Inverter Rows)",
        fontsize=12,
        fontweight="bold",
    )

    specs = (
        (axes[0, 0], wx_unique, "IRRADIATION", "Mean Plant-Level IRRADIATION by Hour"),
        (axes[0, 1], wx_unique, "AMBIENT_TEMPERATURE", "Mean Plant-Level AMBIENT_TEMPERATURE"),
        (axes[1, 0], wx_unique, "MODULE_TEMPERATURE", "Mean Plant-Level MODULE_TEMPERATURE"),
        (axes[1, 1], train_df, "AC_POWER", "Mean Inverter AC_POWER (Dataset-Native Units)"),
    )
    for ax, frame, col, title in specs:
        for plant_id in (4135001, 4136001):
            hourly = frame.loc[frame["PLANT_ID"] == plant_id].groupby("HOUR")[col]
            mean_v = hourly.mean()
            q25 = hourly.quantile(0.25)
            q75 = hourly.quantile(0.75)
            ax.plot(
                mean_v.index,
                mean_v.values,
                marker="o",
                markersize=3.5,
                color=PLANT_COLORS[plant_id],
                label=PLANT_LABELS[plant_id],
            )
            ax.fill_between(
                mean_v.index,
                q25.values,
                q75.values,
                color=PLANT_COLORS[plant_id],
                alpha=0.14,
            )
        ax.set_title(title)
        ax.set_xlabel("Hour of Day (Local Plant Clock)")
        ax.set_ylabel(col)
        ax.set_xticks(range(0, 24, 2))
        ax.legend(fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "07_hourly_generation_and_weather_patterns.png")


def _plot_daily_trends(train_df: pd.DataFrame, figures_dir: Path) -> str:
    """08: Daily mean AC power and unique plant-level irradiation on training set."""
    wx_unique = train_df.drop_duplicates(subset=["PLANT_ID", "DATE_TIME"]).copy()
    wx_unique["DATE_DT"] = pd.to_datetime(wx_unique["DATE"])
    train_dt = train_df.copy()
    train_dt["DATE_DT"] = pd.to_datetime(train_dt["DATE"])

    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    fig.suptitle(
        "Daily Generation & Unique Plant-Level Irradiation Trends\n"
        "Data Partition: Training Only (2020-05-15 to 2020-06-07)",
        fontsize=12,
        fontweight="bold",
    )

    for plant_id in (4135001, 4136001):
        daily_ac = train_dt.loc[train_dt["PLANT_ID"] == plant_id].groupby("DATE_DT")[
            "AC_POWER"
        ].mean()
        axes[0].plot(
            daily_ac.index,
            daily_ac.values,
            marker="o",
            markersize=4,
            color=PLANT_COLORS[plant_id],
            label=PLANT_LABELS[plant_id],
        )

        daily_irr = wx_unique.loc[wx_unique["PLANT_ID"] == plant_id].groupby("DATE_DT")[
            "IRRADIATION"
        ].mean()
        axes[1].plot(
            daily_irr.index,
            daily_irr.values,
            marker="o",
            markersize=4,
            color=PLANT_COLORS[plant_id],
            label=PLANT_LABELS[plant_id],
        )

    axes[0].set_title("Daily Mean Inverter AC_POWER (Dataset-Native Units)")
    axes[0].set_ylabel("Mean AC_POWER")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Daily Mean Plant-Level IRRADIATION (Unique Matched Timestamps)")
    axes[1].set_ylabel("Mean IRRADIATION")
    axes[1].set_xlabel("Date")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "08_daily_generation_trends.png")


def _plot_inverter_output_distributions(train_df: pd.DataFrame, figures_dir: Path) -> str:
    """09: Daytime inverter AC_POWER distributions across all 22 inverters per plant."""
    day_train = train_df.loc[train_df["IS_DAYTIME"]].copy()

    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharey=True)
    fig.suptitle(
        "Inverter-Level Daytime AC_POWER Distributions (IRRADIATION > 0)\n"
        "Data Partition: Training Only (2020-05-15 to 2020-06-07)",
        fontsize=12,
        fontweight="bold",
    )

    for ax, plant_id in zip(axes, (4135001, 4136001), strict=True):
        sub = day_train.loc[day_train["PLANT_ID"] == plant_id]
        order = (
            sub.groupby("INVERTER_ID")["AC_POWER"].median().sort_values().index.tolist()
        )
        sns.boxplot(
            data=sub,
            x="INVERTER_ID",
            y="AC_POWER",
            order=order,
            color=PLANT_COLORS[plant_id],
            fliersize=1.5,
            ax=ax,
        )
        ax.set_title(PLANT_LABELS[plant_id])
        ax.set_xlabel("Inverter SOURCE_KEY (Ordered by Median Training Daytime AC_POWER)")
        ax.set_ylabel("AC_POWER (Dataset-Native Units)")
        ax.tick_params(axis="x", rotation=45, labelsize=8)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "09_inverter_output_distributions.png")


def _plot_threshold_sensitivity(
    audit_report: dict[str, Any],
    figures_dir: Path,
) -> str:
    """10: Training-only sensitivity of zero-AC count across irradiation thresholds."""
    sensitivity = audit_report["training_partition_eda_statistics"]["plants"]

    rows: list[dict[str, Any]] = []
    for plant_key, plant_id in (("plant_4135001", 4135001), ("plant_4136001", 4136001)):
        for item in sensitivity[plant_key]["irradiation_threshold_sensitivity"]:
            rows.append(
                {
                    "Plant": PLANT_LABELS[plant_id],
                    "Threshold": item["rule"],
                    "zero_ac_power_count": item["zero_ac_power_count"],
                    "zero_ac_power_pct": item["zero_ac_power_pct"],
                }
            )
    df_sens = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Zero-AC Power Sensitivity Across Irradiation Thresholds\n"
        "Data Partition: Training Only (2020-05-15 to 2020-06-07)",
        fontsize=12,
        fontweight="bold",
    )

    sns.barplot(
        data=df_sens,
        x="Threshold",
        y="zero_ac_power_count",
        hue="Plant",
        palette={PLANT_LABELS[k]: v for k, v in PLANT_COLORS.items()},
        ax=axes[0],
    )
    axes[0].set_title("Count of Zero-AC Observations Above Irradiation Cutoff")
    axes[0].set_xlabel("Irradiation Cutoff Rule")
    axes[0].set_ylabel("Observations with AC_POWER = 0")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=df_sens,
        x="Threshold",
        y="zero_ac_power_pct",
        hue="Plant",
        palette={PLANT_LABELS[k]: v for k, v in PLANT_COLORS.items()},
        ax=axes[1],
    )
    axes[1].set_title("Share (%) of Zero-AC Observations Above Irradiation Cutoff")
    axes[1].set_xlabel("Irradiation Cutoff Rule")
    axes[1].set_ylabel("Zero-AC Share (%)")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "10_positive_irradiation_zero_power_sensitivity.png")


def _plot_chronological_split_boundaries(
    merged_all: pd.DataFrame,
    figures_dir: Path,
) -> str:
    """11: Daily observation counts illustrating Train / Validation / Held-Out Test windows."""
    daily_counts = (
        merged_all.assign(DATE_DT=pd.to_datetime(merged_all["DATE"]))
        .groupby(["DATE_DT", "PLANT_ID", "SPLIT"])
        .size()
        .reset_index(name="row_count")
    )

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle(
        "Chronological Timestamp-Grouped Split Boundaries (Train / Validation / Test)\n"
        "Data Partition: Full Timeline Observation Counts Only (Test Power Values Excluded)",
        fontsize=12,
        fontweight="bold",
    )

    for plant_id in (4135001, 4136001):
        sub = daily_counts.loc[daily_counts["PLANT_ID"] == plant_id].sort_values("DATE_DT")
        ax.plot(
            sub["DATE_DT"],
            sub["row_count"],
            marker="o",
            markersize=4,
            color=PLANT_COLORS[plant_id],
            label=PLANT_LABELS[plant_id],
        )

    ax.axvspan(
        pd.Timestamp("2020-05-15"),
        pd.Timestamp("2020-06-07 23:59:59"),
        color="#22C55E",
        alpha=0.10,
        label="Train (2020-05-15 to 2020-06-07 | 94,276 rows)",
    )
    ax.axvspan(
        pd.Timestamp("2020-06-08"),
        pd.Timestamp("2020-06-12 23:59:59"),
        color="#FFB020",
        alpha=0.12,
        label="Validation (2020-06-08 to 2020-06-12 | 21,120 rows)",
    )
    ax.axvspan(
        pd.Timestamp("2020-06-13"),
        pd.Timestamp("2020-06-17 23:59:59"),
        color="#EF4444",
        alpha=0.10,
        label="Test Reserved (2020-06-13 to 2020-06-17 | 21,076 rows)",
    )
    ax.axvline(pd.Timestamp("2020-06-08"), color="#FFB020", linestyle="--", linewidth=1.3)
    ax.axvline(pd.Timestamp("2020-06-13"), color="#EF4444", linestyle="--", linewidth=1.3)

    ax.set_title("Daily Merged Inverter-Weather Observation Count Across Splits")
    ax.set_xlabel("Date")
    ax.set_ylabel("Matched Inverter Observations / Day")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.tick_params(axis="x", rotation=30)
    ax.legend(loc="lower left", fontsize=8, ncol=2)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "11_chronological_split_boundaries.png")


def generate_phase2_eda_figures(
    processed_dir: Path,
    figures_dir: Path,
    audit_report: dict[str, Any],
) -> list[str]:
    """Generate all Phase 2 EDA figures strictly guarding test-set power distributions."""
    _configure_style()

    merged_all = pd.read_csv(processed_dir / "solar_merged_all.csv", parse_dates=["DATE_TIME"])
    train_df = pd.read_csv(processed_dir / "train.csv", parse_dates=["DATE_TIME"])

    generated = [
        _plot_missing_data_and_temporal_coverage(merged_all, audit_report, figures_dir),
        _plot_inverter_completeness(audit_report, figures_dir),
        _plot_dc_ac_scaling_discrepancy(train_df, figures_dir),
        _plot_irradiation_vs_ac_power(train_df, figures_dir),
        _plot_temperatures_vs_ac_power(train_df, figures_dir),
        _plot_training_correlation_matrices(train_df, figures_dir),
        _plot_hourly_patterns(train_df, figures_dir),
        _plot_daily_trends(train_df, figures_dir),
        _plot_inverter_output_distributions(train_df, figures_dir),
        _plot_threshold_sensitivity(audit_report, figures_dir),
        _plot_chronological_split_boundaries(merged_all, figures_dir),
    ]
    return generated
