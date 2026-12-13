"""Read-only HTTP orchestration over validated Phase 3 and Phase 4 artifacts."""

import json
import math
from datetime import datetime
from typing import Any

import pandas as pd

from app.core.errors import ApiError
from app.repositories.artifacts import ArtifactRepository
from app.schemas import api as s
from ml.analytics.financial import FinancialScenario, build_plant_financial_scenarios
from ml.inference.validation import InferenceValidationError
from ml.monitoring.config import MODEL_IDS, SIGNALS, MonitoringPolicy
from ml.monitoring.recommendations import recommend
from ml.training.config import OPERATIONAL_REF_MIN_IRRADIATION

TRAIN_START = pd.Timestamp("2020-05-15 00:00:00")
VALIDATION_START = pd.Timestamp("2020-06-08 00:00:00")
VALIDATION_END = pd.Timestamp("2020-06-13 00:00:00")
LIMITATIONS = [
    "Monitoring signals indicate potential underperformance, not confirmed equipment faults.",
    "Native AC_POWER units and plant tariffs are unverified.",
    "Operational-reference deficits are model-relative, not measured recoverable energy.",
    "The five-day validation window does not establish seasonal generalization.",
]


def limitations(repo: ArtifactRepository) -> list[str]:
    if repo.profile == "demo":
        return [
            "All plants, inverters, observations, model fits, thresholds and "
            "scenarios are synthetic.",
            "Demo metrics do not describe the academic Kaggle dataset or real equipment.",
            *LIMITATIONS,
        ]
    return LIMITATIONS


def public_policy(repo: ArtifactRepository) -> dict:
    """Expose the shared rule with an edition-specific policy identity."""
    result = MonitoringPolicy().as_dict()
    result["policy_version"] = repo.external_policy_version(result["policy_version"])
    return result


def provenance(
    repo: ArtifactRepository,
    analysis_partition: str = "validation",
    *,
    model_training_partition: str | None = None,
) -> s.Provenance:
    return s.Provenance(
        **repo.provenance(analysis_partition),
        model_training_partition=model_training_partition,
    )


def window(
    start: str, end: str, *, validation_only: bool = True, aligned: bool = False
) -> tuple[pd.Timestamp, pd.Timestamp, s.Window]:
    try:
        parsed_start = datetime.fromisoformat(start)
        parsed_end = datetime.fromisoformat(end)
    except ValueError as exc:
        raise ApiError(422, "INVALID_WINDOW", "Use ISO 8601 plant-clock timestamps") from exc
    if parsed_start.tzinfo is not None or parsed_end.tzinfo is not None:
        raise ApiError(422, "TIMEZONE_UNSUPPORTED", "Plant-clock timestamps must be naive")
    left, right = pd.Timestamp(parsed_start), pd.Timestamp(parsed_end)
    first = VALIDATION_START if validation_only else TRAIN_START
    if left < first or right > VALIDATION_END:
        if right > VALIDATION_END or left >= VALIDATION_END:
            raise ApiError(403, "RESERVED_PARTITION", "The requested partition is reserved")
        raise ApiError(422, "INVALID_WINDOW", "Window is outside the authorized range")
    if right <= left or right - left > pd.Timedelta(days=7):
        raise ApiError(422, "INVALID_WINDOW", "Window must be positive and at most seven days")
    if aligned and (left != left.floor("15min") or right != right.floor("15min")):
        raise ApiError(422, "INVALID_WINDOW", "Window boundaries must align to 15 minutes")
    return left, right, s.Window(start=left.isoformat(), end_exclusive=right.isoformat())


def plant_id(repo: ArtifactRepository, value: int) -> int:
    if value not in repo.roster:
        raise ApiError(404, "UNKNOWN_PLANT", "Unknown plant")
    return value


def inverter_id(repo: ArtifactRepository, pid: int, value: str | None) -> None:
    if value is not None and value not in repo.roster[pid]:
        raise ApiError(404, "UNKNOWN_INVERTER", "Unknown inverter for plant")


def page(limit: int, offset: int) -> None:
    if isinstance(limit, bool) or isinstance(offset, bool) or not 1 <= limit <= 500 or offset < 0:
        raise ApiError(422, "INVALID_PAGE", "Limit must be 1–500 and offset nonnegative")


def plants(repo: ArtifactRepository) -> s.PlantList:
    items = [
        s.Plant(
            plant_id=pid,
            label=("Aster Fictional Plant" if i == 1 else "Boreal Fictional Plant")
            if repo.profile == "demo"
            else f"Plant {i}",
            inverter_count=len(repo.roster[pid]),
            selected_observed_model_id=repo.external_model_id(MODEL_IDS[pid][0]),
            selected_reference_model_id=repo.external_model_id(MODEL_IDS[pid][1]),
        )
        for i, pid in enumerate(sorted(repo.roster), 1)
    ]
    return s.PlantList(items=items, count=len(items), artifact_provenance=provenance(repo))


def inverters(repo: ArtifactRepository, pid: int, limit: int, offset: int) -> s.InverterList:
    plant_id(repo, pid)
    page(limit, offset)
    frame = repo.table("inverters")
    frame = frame.loc[frame["PLANT_ID"] == pid].sort_values("INVERTER_ID")
    items = []
    for row in frame.iloc[offset : offset + limit].to_dict("records"):
        raw = row["recommendations"]
        recommendations = json.loads(raw) if isinstance(raw, str) else []
        native = row["native_power_unit_hours"]
        items.append(
            s.Inverter(
                inverter_id=row["INVERTER_ID"],
                modeling_observations=int(row["modeling_observations"]),
                expected_observations=int(row["expected_observations"]),
                eligible_observations=int(row["eligible_observations"]),
                persistent_events=int(row["persistent_events"]),
                native_power_unit_hours=float(native) if pd.notna(native) else None,
                recommendations=recommendations,
            )
        )
    return s.InverterList(
        items=items,
        total=len(frame),
        limit=limit,
        offset=offset,
        artifact_provenance=provenance(repo),
    )


def models(repo: ArtifactRepository, pid: int | None = None) -> s.ModelList:
    if pid is not None:
        plant_id(repo, pid)
    items = [
        s.ModelSummary(
            model_id=repo.external_model_id(key),
            plant_id=int(entry["plant_id"]),
            model_type=entry["model_type"],
            training_objective=entry["training_objective"],
            model_version=repo.external_model_version(entry["model_version"]),
            selected=key
            in (MODEL_IDS[int(entry["plant_id"])][0], MODEL_IDS[int(entry["plant_id"])][1]),
        )
        for key, entry in sorted(repo.registry["models"].items())
        if pid is None or entry["plant_id"] == pid
    ]
    return s.ModelList(
        items=items,
        count=len(items),
        artifact_provenance=provenance(
            repo, "train_and_validation_metadata", model_training_partition="train"
        ),
    )


def model_detail(repo: ArtifactRepository, model_id: str) -> s.ModelDetail:
    model_id = repo.internal_model_id(model_id)
    entry = repo.registry["models"].get(model_id)
    if entry is None:
        raise ApiError(404, "UNKNOWN_MODEL", "Unknown model")
    pid = int(entry["plant_id"])
    selected = model_id in MODEL_IDS[pid]
    selection = repo.reports["model_selection"]["plants"][f"plant_{pid}"]
    metrics = entry["validation_metrics"]["clip_zero"]
    return s.ModelDetail(
        model_id=repo.external_model_id(model_id),
        plant_id=pid,
        model_type=entry["model_type"],
        training_objective=entry["training_objective"],
        model_version=repo.external_model_version(entry["model_version"]),
        selected=selected,
        ordered_features=entry["feature_names"],
        intercept=entry["intercept"],
        coefficients=entry["coefficients"],
        equation=entry["equation"],
        train_row_count=entry["train_row_count"],
        train_date_range=entry["train_date_range"],
        training_feature_ranges=entry["training_feature_ranges"],
        validation_overall=s.MetricSet.model_validate(metrics["all_eligible"]),
        validation_daytime=s.MetricSet.model_validate(metrics["irr_ge_0.01"]),
        prediction_policy=entry["post_processing_policy"],
        selection_rationale=selection["rationale"]
        if model_id == selection["selected_model_id"]
        else None,
        scientific_limitations=[
            "R² is explained variance, not percentage prediction accuracy.",
            "Regression coefficients do not establish physical causality.",
            *(
                ["A positive intercept can predict output at zero irradiation."]
                if entry["intercept"] > 0 and entry["feature_names"]
                else []
            ),
            *(
                ["Operational-reference training is target-conditioned."]
                if entry["training_objective"] == "operational_reference"
                else []
            ),
            *selection["limitations_flagged"],
        ],
        artifact_provenance=provenance(
            repo, "train_and_validation_metadata", model_training_partition="train"
        ),
    )


def _predict(
    repo: ArtifactRepository, pid: int, model_id: str | None, rows: list[dict[str, int | float]]
) -> tuple[str, Any, list[Any]]:
    plant_id(repo, pid)
    chosen = repo.internal_model_id(model_id) if model_id else MODEL_IDS[pid][0]
    entry = repo.registry["models"].get(chosen)
    if entry is None:
        raise ApiError(404, "UNKNOWN_MODEL", "Unknown model")
    if entry["plant_id"] != pid:
        raise ApiError(422, "MODEL_PLANT_MISMATCH", "Model belongs to another plant")
    if entry["model_type"] not in ("simple_linear_regression", "multiple_linear_regression"):
        raise ApiError(422, "UNSUPPORTED_MODEL", "Prediction requires a regression model")
    features = entry["feature_names"]
    errors = []
    for index, row in enumerate(rows):
        missing, unexpected = sorted(set(features) - set(row)), sorted(set(row) - set(features))
        if missing or unexpected:
            errors.append({"index": index, "missing": missing, "unexpected": unexpected})
            continue
        for name in features:
            value = row[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                errors.append(
                    {"index": index, "feature": name, "reason": "nonfinite_or_non_numeric"}
                )
                break
            bounds = entry["training_feature_ranges"][name]
            if value < bounds["min"] or value > bounds["max"]:
                errors.append({"index": index, "feature": name, "reason": "outside_training_range"})
                break
            if (
                name == "IRRADIATION"
                and entry["training_objective"] == "operational_reference"
                and value < OPERATIONAL_REF_MIN_IRRADIATION
            ):
                errors.append(
                    {
                        "index": index,
                        "feature": name,
                        "reason": "outside_operational_reference_domain",
                    }
                )
                break
    if errors:
        raise ApiError(
            422,
            "UNSUPPORTED_INPUT_DOMAIN",
            "One or more rows are outside the model contract",
            {"rows": errors},
        )
    try:
        prediction = repo.model(chosen).predict(rows, expected_plant_id=pid)
    except (InferenceValidationError, ValueError) as exc:
        raise ApiError(422, "INVALID_FEATURES", "Model input is invalid") from exc
    if not all(
        math.isfinite(v) for v in (*prediction.predictions_raw, *prediction.predictions_applied)
    ):
        raise ApiError(422, "NUMERIC_RESULT_NOT_FINITE", "Prediction arithmetic is non-finite")
    return chosen, prediction, rows


def predict(repo: ArtifactRepository, request: s.PredictRequest) -> s.PredictionResponse:
    chosen, result, _ = _predict(repo, request.plant_id, request.model_id, [request.features])
    return s.PredictionResponse(
        model_id=repo.external_model_id(chosen),
        model_version=repo.external_model_version(
            repo.registry["models"][chosen]["model_version"]
        ),
        plant_id=request.plant_id,
        training_objective=result.training_objective,
        raw_prediction=result.predictions_raw[0],
        applied_prediction=result.predictions_applied[0],
        prediction_policy=result.policy_applied,
        applicability="supported",
        warnings=result.warnings,
        unit="dataset_native_AC_POWER_per_reporting_inverter",
        artifact_provenance=provenance(repo, "interactive_input", model_training_partition="train"),
    )


def predict_batch(
    repo: ArtifactRepository, request: s.BatchPredictRequest
) -> s.BatchPredictionResponse:
    if not 1 <= len(request.rows) <= 500:
        raise ApiError(422, "INVALID_BATCH_SIZE", "Batch must contain 1–500 observations")
    chosen, result, _ = _predict(repo, request.plant_id, request.model_id, request.rows)
    items = [
        s.PredictionItem(
            index=i,
            raw_prediction=result.predictions_raw[i],
            applied_prediction=result.predictions_applied[i],
            applicability="supported",
            warnings=result.warnings,
        )
        for i in range(len(request.rows))
    ]
    return s.BatchPredictionResponse(
        model_id=repo.external_model_id(chosen),
        model_version=repo.external_model_version(
            repo.registry["models"][chosen]["model_version"]
        ),
        plant_id=request.plant_id,
        training_objective=result.training_objective,
        prediction_policy=result.policy_applied,
        items=items,
        count=len(items),
        unit="dataset_native_AC_POWER_per_reporting_inverter",
        artifact_provenance=provenance(repo, "interactive_input", model_training_partition="train"),
    )


def timeseries(
    repo: ArtifactRepository,
    pid: int,
    inverter: str | None,
    start: str,
    end: str,
    resolution: str,
    aggregation: str,
    limit: int,
    offset: int,
) -> s.TimeSeriesResponse:
    plant_id(repo, pid)
    inverter_id(repo, pid, inverter)
    page(limit, offset)
    if resolution not in ("15min", "hour", "day") or aggregation not in (
        "sum_reporting_inverters",
        "mean_inverter",
    ):
        raise ApiError(422, "INVALID_AGGREGATION", "Unsupported resolution or aggregation")
    left, right, label = window(start, end, validation_only=False, aligned=True)
    if left < VALIDATION_START and right > VALIDATION_START:
        raise ApiError(422, "INVALID_WINDOW", "Query one partition at a time")
    frame = repo.table("train" if left < VALIDATION_START else "validation")
    frame = frame.loc[
        (frame["PLANT_ID"] == pid) & (frame["DATE_TIME"] >= left) & (frame["DATE_TIME"] < right)
    ]
    if inverter is not None:
        frame = frame.loc[frame["INVERTER_ID"] == inverter]
    grid = pd.date_range(left, right, freq="15min", inclusive="left")
    expected_inverters = 1 if inverter else len(repo.roster[pid])
    observed = frame.groupby("DATE_TIME")["AC_POWER"].agg(["sum", "mean", "count"])
    points: list[tuple[pd.Timestamp, float | None, int]] = []
    for timestamp in grid:
        if timestamp in observed.index:
            row = observed.loc[timestamp]
            value = row["sum"] if aggregation == "sum_reporting_inverters" else row["mean"]
            points.append((timestamp, float(value), int(row["count"])))
        else:
            points.append((timestamp, None, 0))
    buckets: dict[pd.Timestamp, list[tuple[pd.Timestamp, float | None, int]]] = {}
    for point in points:
        key = (
            point[0]
            if resolution == "15min"
            else point[0].floor("h" if resolution == "hour" else "D")
        )
        buckets.setdefault(key, []).append(point)
    items = []
    for timestamp, values in sorted(buckets.items()):
        observed_values = [value for _, value, count in values if count]
        items.append(
            s.TimePoint(
                timestamp=timestamp.isoformat(),
                power_native=float(sum(observed_values) / len(observed_values))
                if observed_values
                else None,
                observed_inverter_count=sum(count for _, _, count in values) / len(values),
                expected_inverter_count=expected_inverters,
                observed_timestamp_count=len(observed_values),
                expected_timestamp_count=len(values),
                aggregation="instantaneous_power"
                if resolution == "15min"
                else "temporal_mean_of_timestamp_power",
            )
        )
    return s.TimeSeriesResponse(
        window=label,
        plant_id=pid,
        inverter_id=inverter,
        resolution=resolution,
        aggregation=aggregation,
        items=items[offset : offset + limit],
        total=len(items),
        limit=limit,
        offset=offset,
        artifact_provenance=provenance(repo, "train" if left < VALIDATION_START else "validation"),
    )


def _filtered(
    repo: ArtifactRepository,
    kind: str,
    left: pd.Timestamp,
    right: pd.Timestamp,
    pid: int | None,
    inverter: str | None,
    time_column: str = "DATE_TIME",
) -> pd.DataFrame:
    if pid is not None:
        plant_id(repo, pid)
        inverter_id(repo, pid, inverter)
    elif inverter is not None:
        raise ApiError(422, "PLANT_REQUIRED", "Plant is required with inverter")
    frame = repo.table(kind)
    frame = frame.loc[(frame[time_column] >= left) & (frame[time_column] < right)]
    if pid is not None:
        frame = frame.loc[frame["PLANT_ID"] == pid]
    if inverter is not None:
        frame = frame.loc[frame["INVERTER_ID"] == inverter]
    return frame


def monitoring(
    repo: ArtifactRepository, pid: int | None, inverter: str | None, start: str, end: str
) -> s.MonitoringSummary:
    left, right, label = window(start, end, aligned=True)
    frame = _filtered(repo, "observations", left, right, pid, inverter)
    events = repo.table("events")
    if pid is not None:
        events = events.loc[events["PLANT_ID"] == pid]
    if inverter is not None:
        events = events.loc[events["INVERTER_ID"] == inverter]
    events = events.loc[
        (events["confirmation_timestamp"] >= left) & (events["confirmation_timestamp"] < right)
    ]
    signal_count = {name: int(frame[name].sum()) for name in SIGNALS}
    event_count = {name: int((events["signal_type"] == name).sum()) for name in SIGNALS}
    active = frame[list(SIGNALS)].sum(axis=1) if len(frame) else pd.Series(dtype=int)
    return s.MonitoringSummary(
        window=label,
        observation_count=len(frame),
        monitoring_eligible_count=int(frame["monitoring_eligible"].sum()),
        statistical_threshold_eligible_count=int(frame["residual_threshold"].notna().sum()),
        energy_eligible_endpoint_count=int(frame["energy_eligible_endpoint"].sum()),
        unique_affected_observations=int((active > 0).sum()),
        multiple_signal_observations=int((active > 1).sum()),
        signals=s.SignalCounts(**signal_count),
        persistent_events_by_signal=s.SignalCounts(**event_count),
        policy=public_policy(repo),
        artifact_provenance=provenance(repo),
        scientific_limitations=limitations(repo),
    )


def events(
    repo: ArtifactRepository,
    pid: int | None,
    inverter: str | None,
    signal: str | None,
    start: str,
    end: str,
    semantics: str,
    limit: int,
    offset: int,
) -> s.EventList:
    left, right, label = window(start, end)
    page(limit, offset)
    if pid is not None:
        plant_id(repo, pid)
        inverter_id(repo, pid, inverter)
    elif inverter is not None:
        raise ApiError(422, "PLANT_REQUIRED", "Plant is required with inverter")
    if signal is not None and signal not in SIGNALS:
        raise ApiError(422, "UNKNOWN_SIGNAL", "Unknown monitoring signal")
    if semantics not in ("confirmed_within", "overlaps"):
        raise ApiError(422, "INVALID_EVENT_SEMANTICS", "Unknown event-window semantics")
    frame = repo.table("events")
    if pid is not None:
        frame = frame.loc[frame["PLANT_ID"] == pid]
    if inverter is not None:
        frame = frame.loc[frame["INVERTER_ID"] == inverter]
    if signal is not None:
        frame = frame.loc[frame["signal_type"] == signal]
    if semantics == "confirmed_within":
        frame = frame.loc[
            (frame["confirmation_timestamp"] >= left) & (frame["confirmation_timestamp"] < right)
        ]
    else:
        frame = frame.loc[
            (frame["start_timestamp"] < right) & (frame["last_observed_timestamp"] >= left)
        ]
    frame = frame.sort_values(["confirmation_timestamp", "event_id"])
    observations = repo.table("observations")
    availability_grid = repo.table("availability")
    items = []
    for row in frame.iloc[offset : offset + limit].to_dict("records"):
        overlap = max(
            0.0,
            (
                min(row["last_observed_timestamp"], right) - max(row["start_timestamp"], left)
            ).total_seconds()
            / 60,
        )
        related = observations.loc[
            (observations["PLANT_ID"] == row["PLANT_ID"])
            & (observations["INVERTER_ID"] == row["INVERTER_ID"])
            & (observations["DATE_TIME"] >= row["start_timestamp"])
            & (observations["DATE_TIME"] <= row["last_observed_timestamp"])
        ]
        missing = availability_grid.loc[
            (availability_grid["PLANT_ID"] == row["PLANT_ID"])
            & (availability_grid["INVERTER_ID"] == row["INVERTER_ID"])
            & (availability_grid["DATE_TIME"] >= row["start_timestamp"])
            & (availability_grid["DATE_TIME"] <= row["last_observed_timestamp"])
        ]
        missing_count = int((~missing["merged_modeling_present"]).sum())
        items.append(
            s.Event(
                event_id=row["event_id"],
                signal_type=row["signal_type"],
                plant_id=int(row["PLANT_ID"]),
                inverter_id=row["INVERTER_ID"],
                start_timestamp=row["start_timestamp"].isoformat(),
                confirmation_timestamp=row["confirmation_timestamp"].isoformat(),
                last_observed_timestamp=row["last_observed_timestamp"].isoformat(),
                observation_count=int(row["observation_count"]),
                original_elapsed_duration_minutes=float(row["elapsed_duration_minutes"]),
                overlap_duration_minutes=overlap,
                began_before_window=bool(row["start_timestamp"] < left),
                termination_reason=row["termination_reason"],
                inspection_recommendations=recommend(related, 1, missing_count),
            )
        )
    return s.EventList(
        window=label,
        semantics=semantics,
        items=items,
        total=len(frame),
        limit=limit,
        offset=offset,
        artifact_provenance=provenance(repo),
    )


def availability(
    repo: ArtifactRepository, pid: int | None, inverter: str | None, start: str, end: str
) -> s.AvailabilitySummary:
    left, right, label = window(start, end, aligned=True)
    frame = _filtered(repo, "availability", left, right, pid, inverter)
    counts = {str(key): int(value) for key, value in frame["data_status"].value_counts().items()}
    total = len(frame)
    generation = int(frame["generation_present"].sum())
    modeled = int(frame["merged_modeling_present"].sum())
    return s.AvailabilitySummary(
        window=label,
        expected_observations=total,
        generation_present=generation,
        merged_modeling_present=modeled,
        missing_plant_timestamp=counts.get("missing_plant_generation_timestamp", 0),
        missing_inverter_observation=counts.get("missing_inverter_generation_observation", 0),
        missing_weather_observation=counts.get("missing_weather_observation", 0),
        recorded_zero_generation=counts.get("recorded_zero_generation", 0),
        generation_coverage_pct=100 * generation / total if total else None,
        modeling_coverage_pct=100 * modeled / total if total else None,
        data_status_counts=counts,
        artifact_provenance=provenance(repo),
    )


def energy(repo: ArtifactRepository, pid: int | None, start: str, end: str) -> s.EnergyResponse:
    left, right, label = window(start, end, aligned=True)
    if pid is not None:
        plant_id(repo, pid)
    ledger = repo.table("ledger")
    ledger = ledger.loc[(ledger["start_timestamp"] >= left) & (ledger["end_timestamp"] < right)]
    observations = repo.table("observations")
    observations = observations.loc[
        (observations["DATE_TIME"] >= left) & (observations["DATE_TIME"] < right)
    ]
    ids = [pid] if pid is not None else sorted(repo.roster)
    slots = len(pd.date_range(left, right, freq="15min", inclusive="left"))
    result = []
    for current in ids:
        rows = ledger.loc[ledger["PLANT_ID"] == current]
        observations_plant = observations.loc[observations["PLANT_ID"] == current]
        eligible = {
            (row.INVERTER_ID, row.DATE_TIME)
            for row in observations_plant.itertuples(index=False)
            if row.energy_eligible_endpoint
        }
        eligible_pairs = sum(
            (row.INVERTER_ID, row.start_timestamp) in eligible
            and (row.INVERTER_ID, row.end_timestamp) in eligible
            for row in rows.itertuples(index=False)
        )
        expected = len(repo.roster[current]) * max(0, slots - 1)
        covered = rows.loc[rows["coverage_status"] == "covered"]
        count = len(covered)
        if len(rows) != expected:
            raise ApiError(
                503, "ARTIFACT_INVALID", "Interval ledger does not match the known inverter roster"
            )
        native = float(covered["native_deficit_power_unit_hours"].sum()) if count else None
        stat = float(covered["statistical_flagged_native_hours"].sum()) if count else None
        persistent = float(covered["persistent_event_native_hours"].sum()) if count else None
        result.append(
            s.PlantEnergy(
                plant_id=current,
                status="available" if count else "unavailable_no_eligible_intervals",
                possible_inverter_intervals=expected,
                covered_inverter_intervals=count,
                excluded_inverter_intervals=expected - count,
                eligible_endpoint_pairs=int(eligible_pairs),
                expected_grid_coverage_pct=100 * count / expected if expected else None,
                eligible_endpoint_coverage_pct=100 * count / eligible_pairs
                if eligible_pairs
                else None,
                covered_inverter_hours=count * 0.25,
                excluded_inverter_hours=(expected - count) * 0.25,
                plant_clock_hours=max(0, slots - 1) * 0.25,
                native_power_unit_hours=native,
                statistical_flagged_native_power_unit_hours=stat,
                persistent_event_native_power_unit_hours=persistent,
                unique_persistent_event_intervals=int(covered["persistent_event_interval"].sum()),
            )
        )
    values = [item.native_power_unit_hours for item in result]
    combined = (
        sum(values) if all(value is not None for value in values) and len(values) == 2 else None
    )
    return s.EnergyResponse(
        window=label,
        plants=result,
        combined_native_power_unit_hours=combined,
        artifact_provenance=provenance(repo),
        scientific_limitations=[
            "Plant native scales are unverified; combined native totals are bookkeeping only.",
            "Statistical and persistent subsets overlap and must not be added.",
            *limitations(repo),
        ],
    )


def financial(repo: ArtifactRepository, request: s.FinancialRequest) -> s.FinancialResponse:
    if not request.plant_ids or len(request.plant_ids) != len(set(request.plant_ids)):
        raise ApiError(422, "INVALID_PLANT_SELECTION", "Select distinct supported plants")
    if set(request.scenarios) - set(request.plant_ids):
        raise ApiError(422, "INVALID_SCENARIO", "Scenario references an unselected plant")
    for pid in request.plant_ids:
        plant_id(repo, pid)
    report = energy(repo, None, request.start, request.end)
    selected = [item for item in report.plants if item.plant_id in request.plant_ids]
    assumptions = {}
    try:
        for pid, input_scenario in request.scenarios.items():
            assumptions[pid] = FinancialScenario(
                mode=input_scenario.mode,
                conversion_kw_per_native_unit=input_scenario.conversion_kw_per_native_unit,
                tariff_per_kwh=input_scenario.tariff_per_kwh,
                currency=input_scenario.currency,
            )
        built = build_plant_financial_scenarios(
            {item.plant_id: item.native_power_unit_hours for item in selected}, assumptions
        )
    except (ValueError, OverflowError) as exc:
        raise ApiError(
            422, "INVALID_SCENARIO", "Financial scenario is invalid or non-finite"
        ) from exc
    by_id = {item["plant_id"]: item for item in built}
    items = [
        s.FinancialResult(
            plant_id=item.plant_id,
            mode=by_id[item.plant_id]["mode"],
            native_power_unit_hours=item.native_power_unit_hours,
            effective_conversion_kw_per_native_unit=by_id[item.plant_id][
                "effective_conversion_kw_per_native_unit"
            ],
            estimated_kwh=by_id[item.plant_id]["estimated_kwh"],
            hypothetical_financial_impact=by_id[item.plant_id]["hypothetical_financial_impact"],
            tariff_per_kwh=by_id[item.plant_id]["tariff_per_kwh"],
            currency=by_id[item.plant_id]["currency"],
            status=by_id[item.plant_id]["status"],
            coverage=item,
        )
        for item in selected
    ]
    combined = by_id.get("combined_explicit_assumptions")
    result = (
        s.CombinedFinancial(
            status=combined["status"],
            estimated_kwh=combined["estimated_kwh"],
            hypothetical_financial_impact=combined["hypothetical_financial_impact"],
            currency=combined["currency"],
            tariff_per_kwh=combined["tariff_per_kwh"],
        )
        if combined
        else s.CombinedFinancial(status="unavailable_missing_or_incompatible_assumptions")
    )
    return s.FinancialResponse(
        window=report.window,
        plants=items,
        combined=result,
        artifact_provenance=provenance(repo),
        scientific_limitations=[
            "Unit conversion and tariffs are hypothetical, not verified plant facts.",
            "No annual extrapolation or verified financial loss is provided.",
            *limitations(repo),
        ],
    )


def simulator(repo: ArtifactRepository, request: s.SimulatorRequest) -> s.SimulatorResponse:
    chosen, predictions, _ = _predict(
        repo, request.plant_id, request.model_id, [request.baseline, request.modified]
    )
    baseline, modified = predictions.predictions_applied
    change = modified - baseline
    if not math.isfinite(change):
        raise ApiError(422, "NUMERIC_RESULT_NOT_FINITE", "Simulation arithmetic is non-finite")
    percentage = 100 * change / baseline if abs(baseline) > 1e-9 else None
    if percentage is not None and not math.isfinite(percentage):
        raise ApiError(422, "NUMERIC_RESULT_NOT_FINITE", "Simulation percentage is non-finite")
    entry = repo.registry["models"][chosen]
    return s.SimulatorResponse(
        model_id=repo.external_model_id(chosen),
        model_version=repo.external_model_version(entry["model_version"]),
        baseline_prediction=baseline,
        modified_prediction=modified,
        absolute_change=change,
        percentage_change=percentage,
        equation=entry["equation"],
        prediction_policy=predictions.policy_applied,
        applicability="supported",
        warnings=predictions.warnings,
        artifact_provenance=provenance(repo, "interactive_input", model_training_partition="train"),
        scientific_limitations=[
            "Fitted responses are not causal effects or guaranteed future generation."
        ],
    )


def dashboard(repo: ArtifactRepository) -> s.DashboardResponse:
    overall = repo.reports["plant_summary"]["overall"]
    energy_report = energy(repo, None, "2020-06-08T00:00:00", "2020-06-13T00:00:00")
    selected = [
        item
        for item in models(repo).items
        if item.model_id in (
            repo.external_model_id(MODEL_IDS[4135001][0]),
            repo.external_model_id(MODEL_IDS[4136001][0]),
        )
    ]
    return s.DashboardResponse(
        plant_count=len(repo.roster),
        known_inverter_count=sum(map(len, repo.roster.values())),
        window=energy_report.window,
        validation_observation_count=overall["observation_count"],
        monitoring_eligible_count=overall["eligible_count"],
        unique_affected_observations=overall["unique_observations_with_any_signal"],
        multiple_signal_observations=overall["observations_with_multiple_signals"],
        persistent_events_by_signal=s.SignalCounts(**overall["persistent_events_by_signal"]),
        energy=energy_report,
        selected_models=selected,
        policy=public_policy(repo),
        artifact_provenance=provenance(repo),
        scientific_limitations=limitations(repo),
    )


def dataset(repo: ArtifactRepository) -> s.DatasetResponse:
    manifest = repo.reports["preprocessing_manifest"]
    counts = manifest["transformation_counts"]
    return s.DatasetResponse(
        source=(
            "Independent synthetic solar demonstration; fictional Aster and Boreal plants"
            if repo.profile == "demo"
            else "Kaggle Solar Power Generation Data; locally prepared artifacts"
        ),
        train_window=s.Window(start="2020-05-15T00:00:00", end_exclusive="2020-06-08T00:00:00"),
        validation_window=s.Window(
            start="2020-06-08T00:00:00", end_exclusive="2020-06-13T00:00:00"
        ),
        reserved_test_partition_exposed=False,
        modeling_rows=counts["merged_modeling_rows"],
        train_rows=counts["train_rows"],
        validation_rows=counts["validation_rows"],
        source_partitions=["train", "validation"],
        plants=sorted(repo.roster),
        native_power_unit_confirmed=False,
        artifact_provenance=provenance(repo, "train_and_validation_metadata"),
        scientific_limitations=limitations(repo),
    )
