"""Validation monitoring figures with explicit native-unit and scenario labels."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def generate_figures(
    observations: pd.DataFrame,
    events: pd.DataFrame,
    ledger: pd.DataFrame,
    scores: pd.DataFrame,
    thresholds: list[dict[str, Any]],
    availability: dict[str, Any],
    cutoffs: dict[str, Any],
    quantiles: dict[str, Any],
    persistence: dict[str, Any],
    financial: list[dict[str, Any]],
    figures_dir: Path,
) -> list[str]:
    """Generate 15 deterministic scientific figures from authorized train/validation data."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.figsize": (9, 5), "font.size": 9, "figure.dpi": 110})
    names: list[str] = []

    def save(name: str, title: str, xlabel: str = "", ylabel: str = "") -> None:
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(figures_dir / name, dpi=130)
        plt.close()
        names.append(name)

    eligible = observations.loc[observations["eligibility_reason"] == "eligible"]
    sample = eligible.iloc[:: max(1, len(eligible) // 2500)]
    plt.figure()
    for plant, group in sample.groupby("PLANT_ID"):
        plt.scatter(
            group["observed_prediction"],
            group["reference_prediction"],
            s=5,
            alpha=0.35,
            label=str(plant),
        )
    plt.legend(title="Plant")
    save(
        "01_dual_predictions.png",
        "Validation: observed model vs operational reference",
        "Observed prediction (native power units)",
        "Reference prediction (native power units)",
    )

    plt.figure()
    for plant, group in eligible.groupby("PLANT_ID"):
        hourly = group.groupby("DATE_TIME")[["AC_POWER", "reference_prediction"]].mean()
        plt.plot(hourly.index, hourly["AC_POWER"], lw=0.6, label=f"{plant} actual mean")
        plt.plot(
            hourly.index,
            hourly["reference_prediction"],
            lw=0.6,
            ls="--",
            label=f"{plant} reference mean",
        )
    plt.legend(fontsize=7, ncol=2)
    save(
        "02_generation_timelines.png",
        "Validation inverter-mean timelines",
        "Local plant clock",
        "AC power (native units)",
    )

    plt.figure()
    for bin_name, group in eligible.groupby("irradiation_bin"):
        plt.hist(
            group["reference_residual"], bins=50, density=True, histtype="step", label=bin_name
        )
    plt.legend()
    save(
        "03_residual_distributions.png",
        "Validation reference residuals by irradiation",
        "Actual minus reference (native units)",
        "Density",
    )

    plt.figure()
    plotted = [x for x in thresholds if x["residual_threshold"] is not None]
    labels = [f"{x['plant_id']} {x['bin_name']}" for x in plotted]
    plt.barh(labels, [x["residual_threshold"] for x in plotted])
    save(
        "04_calibrated_thresholds.png",
        "Training-only out-of-sample 5th percentile thresholds",
        "Reference residual (native units)",
        "Plant and irradiation bin",
    )

    plt.figure()
    for plant, group in scores.loc[scores["ELIGIBLE"]].groupby("PLANT_ID"):
        plt.hist(
            group["REFERENCE_RESIDUAL"],
            bins=60,
            density=True,
            histtype="step",
            label=f"{plant} all eligible",
        )
        positive = group.loc[group["AC_POWER"] > 0]
        plt.hist(
            positive["REFERENCE_RESIDUAL"],
            bins=60,
            density=True,
            histtype="step",
            ls="--",
            label=f"{plant} positive actual",
        )
    plt.legend(fontsize=7)
    save(
        "05_calibration_populations.png",
        "Training calibration: all eligible vs positive output",
        "Reference residual (native units)",
        "Density",
    )

    plt.figure()
    plt.plot(list(cutoffs), [v["eligible_count"] for v in cutoffs.values()], marker="o")
    save(
        "06_cutoff_sensitivity.png",
        "Validation eligibility by irradiation cutoff",
        "Minimum irradiation (native units)",
        "Eligible observations",
    )

    plt.figure()
    plt.plot(
        list(quantiles), [v["statistical_deviation_count"] for v in quantiles.values()], marker="o"
    )
    save(
        "07_threshold_sensitivity.png",
        "Validation statistical deviation count",
        "Training lower-tail quantile",
        "Flagged observations",
    )

    plt.figure()
    if not events.empty:
        plt.bar(
            events["signal_type"].value_counts().index, events["signal_type"].value_counts().values
        )
    save(
        "08_persistent_events.png",
        "Validation persistent events by signal",
        "Signal",
        "Retrospective event count",
    )

    plt.figure()
    zero = eligible.loc[eligible["zero_output"]]
    if not zero.empty:
        daily = zero.groupby([zero["DATE_TIME"].dt.date, "PLANT_ID"]).size().unstack(fill_value=0)
        for plant in daily.columns:
            plt.plot(daily.index, daily[plant], marker="o", label=str(plant))
        plt.legend(title="Plant")
    save(
        "09_zero_output_timeline.png",
        "Validation zero output during eligible irradiation",
        "Local date",
        "Observed zero-output rows",
    )

    plt.figure()
    gaps = (
        eligible.groupby(["PLANT_ID", "INVERTER_ID"])["relative_reference_gap_pct"]
        .median()
        .dropna()
    )
    if len(gaps):
        plt.bar(range(len(gaps)), gaps.to_numpy())
    save(
        "10_inverter_gaps.png",
        "Validation median model-relative gap by inverter",
        "Inverter index (plant, ID sorted)",
        "Reference gap (%)",
    )

    plt.figure()
    for plant, data in availability["plants"].items():
        plt.bar(f"{plant} gen", data["generation_coverage_pct"])
        plt.bar(f"{plant} merged", data["merged_modeling_coverage_pct"])
    save(
        "11_availability.png",
        "Validation observation coverage",
        "Plant and coverage type",
        "Expected inverter-slot coverage (%)",
    )

    plt.figure()
    plt.plot(
        list(persistence), [v["persistent_event_count"] for v in persistence.values()], marker="o"
    )
    save(
        "12_persistence_sensitivity.png",
        "Validation event count by persistence minimum",
        "Consecutive flagged observations",
        "Retrospective events",
    )

    plt.figure()
    coverage = ledger["coverage_status"].value_counts()
    plt.barh(coverage.index, coverage.values)
    save(
        "13_integration_coverage.png",
        "Validation expected inverter intervals",
        "Interval count",
        "Coverage status",
    )

    plt.figure()
    covered = ledger.loc[ledger["coverage_status"] == "covered"].sort_values("end_timestamp")
    if len(covered):
        cumulative = (
            covered.groupby("end_timestamp")["native_deficit_power_unit_hours"].sum().cumsum()
        )
        plt.plot(cumulative.index, cumulative.to_numpy())
    save(
        "14_cumulative_deficit.png",
        "Validation cumulative integrated reference deficit",
        "Local plant clock",
        "Native power-unit-hours",
    )

    plt.figure()
    money = [item for item in financial if item["hypothetical_financial_impact"] is not None]
    if money:
        plt.bar(
            [f"{item['mode']} {item['tariff_per_kwh']:g}" for item in money],
            [item["hypothetical_financial_impact"] for item in money],
        )
        plt.xticks(rotation=60, ha="right")
    save(
        "15_financial_scenarios.png",
        "Hypothetical INR scenarios; explicit native-to-kW assumptions",
        "Assumed unit mode and INR/kWh tariff",
        "Hypothetical INR impact",
    )
    return names
