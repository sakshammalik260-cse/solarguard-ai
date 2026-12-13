"""Typed Phase 5 HTTP contracts; no Pandas objects cross this boundary."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

Number = Annotated[StrictFloat | StrictInt, Field(allow_inf_nan=False)]


class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Provenance(StrictSchema):
    snapshot_id: str
    model_version: str
    policy_version: str
    analysis_partition: Literal[
        "train", "validation", "interactive_input", "train_and_validation_metadata"
    ]
    model_training_partition: Literal["train"] | None = None
    edition: Literal["academic", "synthetic_demo"] = "academic"


class ReadinessCheck(StrictSchema):
    name: str
    status: str
    code: str | None = None


class ReadinessResponse(StrictSchema):
    status: Literal["ready", "unavailable"]
    checks: list[ReadinessCheck]


class Plant(StrictSchema):
    plant_id: int
    label: str
    inverter_count: int
    selected_observed_model_id: str
    selected_reference_model_id: str


class PlantDetail(Plant):
    artifact_provenance: Provenance


class PlantList(StrictSchema):
    items: list[Plant]
    count: int
    artifact_provenance: Provenance


class Inverter(StrictSchema):
    inverter_id: str
    modeling_observations: int
    expected_observations: int
    eligible_observations: int
    persistent_events: int
    native_power_unit_hours: float | None
    recommendations: list[dict[str, str]]


class InverterList(StrictSchema):
    items: list[Inverter]
    total: int
    limit: int
    offset: int
    artifact_provenance: Provenance


class ModelSummary(StrictSchema):
    model_id: str
    plant_id: int
    model_type: str
    training_objective: str
    model_version: str
    selected: bool
    training_partition: Literal["train"] = "train"
    validation_metrics_partition: Literal["validation"] = "validation"


class ModelList(StrictSchema):
    items: list[ModelSummary]
    count: int
    artifact_provenance: Provenance


class MetricSet(StrictSchema):
    mae: float | None = None
    mse: float | None = None
    rmse: float | None = None
    r2: float | None = None
    sample_count: int | None = None
    mean_signed_residual: float | None = None
    zero_power_count: int | None = None
    zero_power_share_pct: float | None = None


class ModelDetail(ModelSummary):
    ordered_features: list[str]
    intercept: float
    coefficients: dict[str, float]
    equation: str
    train_row_count: int
    train_date_range: dict[str, str]
    training_feature_ranges: dict[str, dict[str, float]]
    validation_overall: MetricSet
    validation_daytime: MetricSet
    prediction_policy: str
    selection_rationale: str | None
    scientific_limitations: list[str]
    artifact_provenance: Provenance


class PredictRequest(StrictSchema):
    plant_id: StrictInt
    model_id: str | None = None
    features: dict[str, Number]


class BatchPredictRequest(StrictSchema):
    plant_id: StrictInt
    model_id: str | None = None
    rows: list[dict[str, Number]]


class PredictionItem(StrictSchema):
    index: int
    raw_prediction: float
    applied_prediction: float
    applicability: str
    warnings: list[str]


class PredictionResponse(StrictSchema):
    model_id: str
    model_version: str
    plant_id: int
    training_objective: str
    raw_prediction: float
    applied_prediction: float
    prediction_policy: str
    applicability: str
    warnings: list[str]
    unit: str
    artifact_provenance: Provenance


class BatchPredictionResponse(StrictSchema):
    model_id: str
    model_version: str
    plant_id: int
    training_objective: str
    prediction_policy: str
    items: list[PredictionItem]
    count: int
    unit: str
    artifact_provenance: Provenance


class Window(StrictSchema):
    start: str
    end_exclusive: str


class TimePoint(StrictSchema):
    timestamp: str
    power_native: float | None
    observed_inverter_count: float
    expected_inverter_count: int
    observed_timestamp_count: int
    expected_timestamp_count: int
    aggregation: str


class TimeSeriesResponse(StrictSchema):
    window: Window
    plant_id: int
    inverter_id: str | None
    resolution: str
    aggregation: str
    items: list[TimePoint]
    total: int
    limit: int
    offset: int
    artifact_provenance: Provenance


class SignalCounts(StrictSchema):
    statistical_deviation: int
    reference_gap: int
    zero_output: int


class MonitoringSummary(StrictSchema):
    window: Window
    observation_count: int
    monitoring_eligible_count: int
    statistical_threshold_eligible_count: int
    energy_eligible_endpoint_count: int
    unique_affected_observations: int
    multiple_signal_observations: int
    signals: SignalCounts
    persistent_events_by_signal: SignalCounts
    policy: dict[str, str | int | float | bool]
    artifact_provenance: Provenance
    scientific_limitations: list[str]


class Event(StrictSchema):
    event_id: str
    signal_type: str
    plant_id: int
    inverter_id: str
    start_timestamp: str
    confirmation_timestamp: str
    last_observed_timestamp: str
    observation_count: int
    original_elapsed_duration_minutes: float
    overlap_duration_minutes: float
    began_before_window: bool
    termination_reason: str
    inspection_recommendations: list[dict[str, str]]


class EventList(StrictSchema):
    window: Window
    semantics: str
    items: list[Event]
    total: int
    limit: int
    offset: int
    artifact_provenance: Provenance


class AvailabilitySummary(StrictSchema):
    window: Window
    expected_observations: int
    generation_present: int
    merged_modeling_present: int
    missing_plant_timestamp: int
    missing_inverter_observation: int
    missing_weather_observation: int
    recorded_zero_generation: int
    generation_coverage_pct: float | None
    modeling_coverage_pct: float | None
    data_status_counts: dict[str, int]
    artifact_provenance: Provenance


class MonitoringObservation(StrictSchema):
    timestamp: str
    plant_id: int
    inverter_id: str
    irradiation: float | None
    actual_power: float | None
    observed_prediction: float | None
    reference_prediction: float | None
    observed_residual: float | None
    reference_residual: float | None
    positive_reference_deficit: float | None
    relative_reference_gap_pct: float | None
    residual_threshold: float | None
    monitoring_eligible: bool
    statistical_deviation: bool
    reference_gap: bool
    zero_output: bool
    persistent_event_membership: bool
    monitoring_status: str
    observed_model_id: str
    reference_model_id: str


class ObservationList(StrictSchema):
    window: Window
    items: list[MonitoringObservation]
    total: int
    limit: int
    offset: int
    artifact_provenance: Provenance


class ComparisonPoint(StrictSchema):
    timestamp: str
    actual_power: float | None
    observed_prediction: float | None
    reference_prediction: float | None
    contributing_observations: int
    possible_observations: int


class ComparisonSeries(StrictSchema):
    window: Window
    plant_id: int
    inverter_id: str | None
    resolution: str
    aggregation: str
    items: list[ComparisonPoint]
    total: int
    limit: int
    offset: int
    eligible_observations: int
    possible_observations: int
    population_rule: str
    artifact_provenance: Provenance


class ModelObservation(StrictSchema):
    timestamp: str
    inverter_id: str
    irradiation: float
    actual_power: float
    raw_prediction: float
    applied_prediction: float


class ModelObservationSample(StrictSchema):
    model_id: str
    plant_id: int
    source_partition: Literal["train", "validation"]
    evaluation_partition: Literal["validation"] | None
    items: list[ModelObservation]
    sample_count: int
    eligible_population_size: int
    sampling_method: str
    eligibility_rule: str
    artifact_provenance: Provenance


class ResidualPoint(StrictSchema):
    timestamp: str
    inverter_id: str
    irradiation: float | None
    actual_power: float | None
    predicted_power: float | None
    signed_residual: float
    positive_reference_deficit: float | None
    residual_threshold: float | None
    statistical_deviation: bool
    reference_gap: bool
    zero_output: bool


class ResidualSample(StrictSchema):
    window: Window
    plant_id: int
    inverter_id: str | None
    residual_type: Literal["observed", "reference"]
    items: list[ResidualPoint]
    sample_count: int
    eligible_population_size: int
    sampling_method: str
    artifact_provenance: Provenance


class CalibrationThreshold(StrictSchema):
    plant_id: int
    bin_name: str
    observation_count: int
    positive_output_count: int
    timestamp_count: int
    day_count: int
    residual_threshold: float
    conditional_threshold: float | None
    absolute_deficit_floor: float
    denominator_floor: float
    median_residual: float
    mad_residual: float
    pooled_bins: list[str]


class ThresholdSensitivity(StrictSchema):
    residual_quantile: float
    statistical_deviation_count: int
    persistent_event_count: int


class PersistenceSensitivity(StrictSchema):
    consecutive_observations: int
    persistent_event_count: int


class CalibrationExplorer(StrictSchema):
    source_partition: Literal["train"]
    sensitivity_partition: Literal["validation"]
    policy_version: str
    thresholds: list[CalibrationThreshold]
    fold_count: int
    all_eligible_includes_zero_output: bool
    conditional_positive_output_is_diagnostic_only: bool
    threshold_sensitivity_all_plants: list[ThresholdSensitivity]
    persistence_sensitivity_all_plants: list[PersistenceSensitivity]
    scientific_limitations: list[str]
    artifact_provenance: Provenance


class AvailabilitySlot(StrictSchema):
    timestamp: str
    plant_id: int
    inverter_id: str
    generation_present: bool
    weather_present: bool
    merged_modeling_present: bool
    data_status: str
    monitoring_status: str | None


class AvailabilityGrid(StrictSchema):
    window: Window
    items: list[AvailabilitySlot]
    total: int
    limit: int
    offset: int
    artifact_provenance: Provenance


class PlantEnergy(StrictSchema):
    plant_id: int
    status: str
    possible_inverter_intervals: int
    covered_inverter_intervals: int
    excluded_inverter_intervals: int
    eligible_endpoint_pairs: int
    expected_grid_coverage_pct: float | None
    eligible_endpoint_coverage_pct: float | None
    covered_inverter_hours: float
    excluded_inverter_hours: float
    plant_clock_hours: float
    native_power_unit_hours: float | None
    statistical_flagged_native_power_unit_hours: float | None
    persistent_event_native_power_unit_hours: float | None
    unique_persistent_event_intervals: int


class EnergyResponse(StrictSchema):
    window: Window
    plants: list[PlantEnergy]
    combined_native_power_unit_hours: float | None
    combined_native_units_are_physically_comparable: bool = False
    artifact_provenance: Provenance
    scientific_limitations: list[str]


class ScenarioInput(StrictSchema):
    mode: Literal["native", "watt", "kilowatt", "custom"] = "native"
    conversion_kw_per_native_unit: Number | None = None
    tariff_per_kwh: Number | None = None
    currency: Literal["INR", "USD", "EUR", "GBP"] = "INR"


class FinancialRequest(StrictSchema):
    plant_ids: list[StrictInt] = Field(default_factory=lambda: [4135001, 4136001])
    scenarios: dict[int, ScenarioInput] = Field(default_factory=dict)
    start: str = "2020-06-08T00:00:00"
    end: str = "2020-06-13T00:00:00"


class FinancialResult(StrictSchema):
    plant_id: int
    mode: str
    native_power_unit_hours: float | None
    effective_conversion_kw_per_native_unit: float | None
    estimated_kwh: float | None
    hypothetical_financial_impact: float | None
    tariff_per_kwh: float | None
    currency: str
    status: str
    coverage: PlantEnergy


class CombinedFinancial(StrictSchema):
    status: str
    estimated_kwh: float | None = None
    hypothetical_financial_impact: float | None = None
    currency: str | None = None
    tariff_per_kwh: float | None = None


class FinancialResponse(StrictSchema):
    window: Window
    plants: list[FinancialResult]
    combined: CombinedFinancial
    artifact_provenance: Provenance
    scientific_limitations: list[str]
    scenario_assumptions_are_hypothetical: Literal[True] = True


class SimulatorRequest(StrictSchema):
    plant_id: StrictInt
    model_id: str | None = None
    baseline: dict[str, Number]
    modified: dict[str, Number]


class SimulatorResponse(StrictSchema):
    model_id: str
    model_version: str
    baseline_prediction: float
    modified_prediction: float
    absolute_change: float
    percentage_change: float | None
    equation: str
    prediction_policy: str
    applicability: str
    warnings: list[str]
    artifact_provenance: Provenance
    scientific_limitations: list[str]


class DashboardResponse(StrictSchema):
    plant_count: int
    known_inverter_count: int
    window: Window
    validation_observation_count: int
    monitoring_eligible_count: int
    unique_affected_observations: int
    multiple_signal_observations: int
    persistent_events_by_signal: SignalCounts
    energy: EnergyResponse
    selected_models: list[ModelSummary]
    policy: dict[str, str | int | float | bool]
    artifact_provenance: Provenance
    scientific_limitations: list[str]


class DatasetResponse(StrictSchema):
    source: str
    train_window: Window
    validation_window: Window
    reserved_test_partition_exposed: bool
    modeling_rows: int
    train_rows: int
    validation_rows: int
    source_partitions: list[Literal["train", "validation"]]
    plants: list[int]
    native_power_unit_confirmed: bool
    artifact_provenance: Provenance
    scientific_limitations: list[str]
