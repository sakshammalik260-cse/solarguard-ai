"""Bounded, read-only views over the published regression and monitoring snapshot."""

import math

import pandas as pd

from app.core.errors import ApiError
from app.repositories.artifacts import ArtifactRepository
from app.schemas import api as s
from app.services import analytics as a
from ml.monitoring.config import SIGNALS
from ml.training.config import OPERATIONAL_REF_MIN_IRRADIATION


def finite(value) -> float | None:
    """Map unavailable artifact cells to JSON null without leaking NaN/Infinity."""
    if value is None or pd.isna(value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def sample(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Even deterministic indices after timestamp/inverter sorting; no error selection."""
    if len(frame) <= limit:
        return frame
    if limit == 1:
        return frame.iloc[[0]]
    return frame.iloc[[i * (len(frame) - 1) // (limit - 1) for i in range(limit)]]


def monitoring_observations(
    repo: ArtifactRepository,
    pid: int | None,
    inverter: str | None,
    start: str,
    end: str,
    signal: str | None,
    eligible: bool | None,
    limit: int,
    offset: int,
) -> s.ObservationList:
    left, right, label = a.window(start, end, aligned=True)
    a.page(limit, offset)
    if signal is not None and signal not in SIGNALS:
        raise ApiError(422, "UNKNOWN_SIGNAL", "Unknown monitoring signal")
    frame = a._filtered(repo, "observations", left, right, pid, inverter)
    if signal:
        frame = frame.loc[frame[signal]]
    if eligible is not None:
        frame = frame.loc[frame["monitoring_eligible"] == eligible]
    frame = frame.sort_values(["DATE_TIME", "PLANT_ID", "INVERTER_ID"])
    items = []
    for row in frame.iloc[offset : offset + limit].to_dict("records"):
        items.append(
            s.MonitoringObservation(
                timestamp=row["DATE_TIME"].isoformat(),
                plant_id=int(row["PLANT_ID"]),
                inverter_id=row["INVERTER_ID"],
                irradiation=finite(row["IRRADIATION"]),
                actual_power=finite(row["AC_POWER"]),
                observed_prediction=finite(row["observed_prediction"]),
                reference_prediction=finite(row["reference_prediction"]),
                observed_residual=finite(row["observed_residual"]),
                reference_residual=finite(row["reference_residual"]),
                positive_reference_deficit=finite(row["positive_reference_deficit"]),
                relative_reference_gap_pct=finite(row["relative_reference_gap_pct"]),
                residual_threshold=finite(row["residual_threshold"]),
                monitoring_eligible=bool(row["monitoring_eligible"]),
                statistical_deviation=bool(row["statistical_deviation"]),
                reference_gap=bool(row["reference_gap"]),
                zero_output=bool(row["zero_output"]),
                persistent_event_membership=any(
                    pd.notna(row[f"{name}_event_id"]) for name in SIGNALS
                ),
                monitoring_status=str(row["status"]),
                observed_model_id=repo.external_model_id(row["observed_model_id"]),
                reference_model_id=repo.external_model_id(row["reference_model_id"]),
            )
        )
    return s.ObservationList(
        window=label,
        items=items,
        total=len(frame),
        limit=limit,
        offset=offset,
        artifact_provenance=a.provenance(repo),
    )


def comparison_series(
    repo: ArtifactRepository,
    pid: int,
    inverter: str | None,
    start: str,
    end: str,
    resolution: str,
    aggregation: str,
    limit: int,
    offset: int,
) -> s.ComparisonSeries:
    a.plant_id(repo, pid)
    a.inverter_id(repo, pid, inverter)
    a.page(limit, offset)
    left, right, label = a.window(start, end, aligned=True)
    frequencies = {"15min": "15min", "hour": "h", "day": "D"}
    if resolution not in frequencies or aggregation not in (
        "sum_reporting_inverters",
        "mean_inverter",
    ):
        raise ApiError(422, "INVALID_AGGREGATION", "Unsupported resolution or aggregation")
    source = a._filtered(repo, "observations", left, right, pid, inverter)
    source = source.loc[
        source[["AC_POWER", "observed_prediction", "reference_prediction"]].notna().all(axis=1)
    ].copy()
    source["bucket"] = source["DATE_TIME"].dt.floor(frequencies[resolution])
    availability = a._filtered(repo, "availability", left, right, pid, inverter).copy()
    availability["bucket"] = availability["DATE_TIME"].dt.floor(frequencies[resolution])
    buckets = pd.date_range(
        left.floor(frequencies[resolution]), right, freq=frequencies[resolution], inclusive="left"
    )
    items = []
    for bucket in buckets[offset : offset + limit]:
        group = source.loc[source["bucket"] == bucket]
        slots = availability.loc[availability["bucket"] == bucket]
        if group.empty:
            values = (None, None, None)
        elif resolution == "15min":
            reducer = "sum" if aggregation == "sum_reporting_inverters" else "mean"
            values = tuple(
                float(getattr(group[column], reducer)())
                for column in ("AC_POWER", "observed_prediction", "reference_prediction")
            )
        else:
            # First combine reporting inverters at each timestamp, then average power over time.
            per_timestamp = group.groupby("DATE_TIME")[
                ["AC_POWER", "observed_prediction", "reference_prediction"]
            ]
            values_frame = (
                per_timestamp.sum()
                if aggregation == "sum_reporting_inverters"
                else per_timestamp.mean()
            )
            values = tuple(
                float(values_frame[column].mean())
                for column in ("AC_POWER", "observed_prediction", "reference_prediction")
            )
        items.append(
            s.ComparisonPoint(
                timestamp=bucket.isoformat(),
                actual_power=values[0],
                observed_prediction=values[1],
                reference_prediction=values[2],
                contributing_observations=len(group),
                possible_observations=len(slots),
            )
        )
    return s.ComparisonSeries(
        window=label,
        plant_id=pid,
        inverter_id=inverter,
        resolution=resolution,
        aggregation=aggregation,
        items=items,
        total=len(buckets),
        limit=limit,
        offset=offset,
        eligible_observations=len(source),
        possible_observations=len(availability),
        population_rule=(
            "All three power series use rows with actual, observed-model and reference-model "
            "values; empty buckets are null. Inverter power is combined per timestamp before "
            "hourly or daily averaging."
        ),
        artifact_provenance=a.provenance(repo),
    )


def model_observations(
    repo: ArtifactRepository,
    model_id: str,
    partition: str,
    limit: int,
) -> s.ModelObservationSample:
    a.page(limit, 0)
    if partition not in ("train", "validation"):
        raise ApiError(422, "INVALID_PARTITION", "Use train or validation; test is reserved")
    model_id = repo.internal_model_id(model_id)
    entry = repo.registry["models"].get(model_id)
    if entry is None:
        raise ApiError(404, "UNKNOWN_MODEL", "Unknown model")
    if entry["model_type"] not in ("simple_linear_regression", "multiple_linear_regression"):
        raise ApiError(
            422, "UNSUPPORTED_MODEL", "Regression observations require a fitted regression"
        )
    frame = repo.table(partition)
    frame = frame.loc[frame["PLANT_ID"] == entry["plant_id"]].copy()
    features = entry["feature_names"]
    for feature in features:
        bounds = entry["training_feature_ranges"][feature]
        frame = frame.loc[frame[feature].between(bounds["min"], bounds["max"])]
    if entry["training_objective"] == "operational_reference":
        frame = frame.loc[frame["IRRADIATION"] >= OPERATIONAL_REF_MIN_IRRADIATION]
    frame = frame.dropna(subset=["AC_POWER", *features]).sort_values(["DATE_TIME", "INVERTER_ID"])
    population = len(frame)
    items = []
    for row in sample(frame, limit).to_dict("records"):
        raw = float(
            entry["intercept"]
            + sum(entry["coefficients"][feature] * row[feature] for feature in features)
        )
        if not math.isfinite(raw):
            raise ApiError(422, "NUMERIC_RESULT_NOT_FINITE", "Model arithmetic is non-finite")
        items.append(
            s.ModelObservation(
                timestamp=row["DATE_TIME"].isoformat(),
                inverter_id=row["INVERTER_ID"],
                irradiation=float(row["IRRADIATION"]),
                actual_power=float(row["AC_POWER"]),
                raw_prediction=raw,
                applied_prediction=max(0.0, raw),
            )
        )
    return s.ModelObservationSample(
        model_id=repo.external_model_id(model_id),
        plant_id=int(entry["plant_id"]),
        source_partition=partition,
        evaluation_partition="validation" if partition == "validation" else None,
        items=items,
        sample_count=len(items),
        eligible_population_size=population,
        sampling_method=(
            "Evenly spaced deterministic indices after timestamp and inverter ordering; "
            "no error- or output-based selection"
        ),
        eligibility_rule=(
            "Finite target and model features within recorded training feature ranges; "
            "operational-reference models additionally require their supported irradiation domain"
        ),
        artifact_provenance=a.provenance(repo, partition, model_training_partition="train"),
    )


def residuals(
    repo: ArtifactRepository,
    pid: int,
    inverter: str | None,
    start: str,
    end: str,
    residual_type: str,
    min_irradiation: float | None,
    max_irradiation: float | None,
    limit: int,
) -> s.ResidualSample:
    a.page(limit, 0)
    left, right, label = a.window(start, end, aligned=True)
    if residual_type not in ("observed", "reference"):
        raise ApiError(422, "INVALID_RESIDUAL_TYPE", "Use observed or reference")
    if any(
        v is not None and (not math.isfinite(v) or v < 0)
        for v in (min_irradiation, max_irradiation)
    ) or (
        min_irradiation is not None
        and max_irradiation is not None
        and min_irradiation > max_irradiation
    ):
        raise ApiError(422, "INVALID_IRRADIATION_RANGE", "Irradiation range is invalid")
    frame = a._filtered(repo, "observations", left, right, pid, inverter)
    residual_column = "observed_residual" if residual_type == "observed" else "reference_residual"
    frame = frame.dropna(subset=[residual_column])
    if min_irradiation is not None:
        frame = frame.loc[frame["IRRADIATION"] >= min_irradiation]
    if max_irradiation is not None:
        frame = frame.loc[frame["IRRADIATION"] <= max_irradiation]
    frame = frame.sort_values(["DATE_TIME", "INVERTER_ID"])
    population = len(frame)
    items = [
        s.ResidualPoint(
            timestamp=row["DATE_TIME"].isoformat(),
            inverter_id=row["INVERTER_ID"],
            irradiation=finite(row["IRRADIATION"]),
            actual_power=finite(row["AC_POWER"]),
            predicted_power=finite(
                row[
                    "observed_prediction" if residual_type == "observed" else "reference_prediction"
                ]
            ),
            signed_residual=float(row[residual_column]),
            positive_reference_deficit=finite(row["positive_reference_deficit"])
            if residual_type == "reference"
            else None,
            residual_threshold=finite(row["residual_threshold"])
            if residual_type == "reference"
            else None,
            statistical_deviation=bool(row["statistical_deviation"]),
            reference_gap=bool(row["reference_gap"]),
            zero_output=bool(row["zero_output"]),
        )
        for row in sample(frame, limit).to_dict("records")
    ]
    return s.ResidualSample(
        window=label,
        plant_id=pid,
        inverter_id=inverter,
        residual_type=residual_type,
        items=items,
        sample_count=len(items),
        eligible_population_size=population,
        sampling_method=(
            "Evenly spaced deterministic indices after timestamp and inverter ordering; "
            "no residual-based selection"
        ),
        artifact_provenance=a.provenance(repo),
    )


def calibration(repo: ArtifactRepository, pid: int | None) -> s.CalibrationExplorer:
    if pid is not None:
        a.plant_id(repo, pid)
    report = repo.reports["calibration_manifest"]
    thresholds = repo.reports["threshold_sensitivity"]["quantile"]
    persistence = repo.reports["persistence_sensitivity"]
    return s.CalibrationExplorer(
        source_partition="train",
        sensitivity_partition="validation",
        policy_version=repo.external_policy_version("0.4.0-provisional"),
        thresholds=[
            s.CalibrationThreshold.model_validate(item)
            for item in report["thresholds"]
            if pid is None or item["plant_id"] == pid
        ],
        fold_count=sum(pid is None or item["plant_id"] == pid for item in report["folds"]),
        all_eligible_includes_zero_output=report["all_eligible_includes_zero_output"],
        conditional_positive_output_is_diagnostic_only=report[
            "conditional_positive_output_is_diagnostic_only"
        ],
        threshold_sensitivity_all_plants=[
            s.ThresholdSensitivity(
                residual_quantile=float(setting),
                statistical_deviation_count=item["statistical_deviation_count"],
                persistent_event_count=item["persistent_event_count"],
            )
            for setting, item in sorted(thresholds.items(), key=lambda pair: float(pair[0]))
        ],
        persistence_sensitivity_all_plants=[
            s.PersistenceSensitivity(
                consecutive_observations=int(setting),
                persistent_event_count=item["persistent_event_count"],
            )
            for setting, item in sorted(persistence.items(), key=lambda pair: int(pair[0]))
        ],
        scientific_limitations=[
            "Training-only folds calibrate provisional thresholds; validation is for monitoring.",
            "Conditional positive-output thresholds are diagnostics, not healthy-equipment truth.",
            "Only calibration summaries were retained; raw calibration residuals are unavailable.",
        ],
        artifact_provenance=a.provenance(
            repo, "train_and_validation_metadata", model_training_partition="train"
        ),
    )


def availability_grid(
    repo: ArtifactRepository,
    pid: int | None,
    inverter: str | None,
    start: str,
    end: str,
    limit: int,
    offset: int,
) -> s.AvailabilityGrid:
    a.page(limit, offset)
    left, right, label = a.window(start, end, aligned=True)
    frame = a._filtered(repo, "availability", left, right, pid, inverter)
    frame = frame.sort_values(["DATE_TIME", "PLANT_ID", "INVERTER_ID"])
    items = [
        s.AvailabilitySlot(
            timestamp=row["DATE_TIME"].isoformat(),
            plant_id=int(row["PLANT_ID"]),
            inverter_id=row["INVERTER_ID"],
            generation_present=bool(row["generation_present"]),
            weather_present=bool(row["weather_present"]),
            merged_modeling_present=bool(row["merged_modeling_present"]),
            data_status=row["data_status"],
            monitoring_status=None
            if pd.isna(row["monitoring_status"])
            else str(row["monitoring_status"]),
        )
        for row in frame.iloc[offset : offset + limit].to_dict("records")
    ]
    return s.AvailabilityGrid(
        window=label,
        items=items,
        total=len(frame),
        limit=limit,
        offset=offset,
        artifact_provenance=a.provenance(repo),
    )
