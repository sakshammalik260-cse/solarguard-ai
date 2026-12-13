# Phase 7 API contracts (`v0.7.0` published)

Six Phase 7 diagnostic responses add typed schemas without changing the first 18 routes. `GET /monitoring/observations` accepts plant, inverter, naive start/exclusive end, signal, eligibility, limit and offset. `GET /monitoring/timeseries` requires a plant and accepts inverter, window, `15min|hour|day`, `sum_reporting_inverters|mean_inverter`, limit and offset. `GET /models/{model_id}/observations` accepts `partition=train|validation` and a sample limit. `GET /monitoring/residuals` requires a plant and accepts inverter, window, `residual_type=observed|reference`, irradiation bounds and sample limit. `GET /monitoring/calibration` accepts an optional plant; sensitivity arrays always describe all plants. `GET /monitoring/availability-grid` accepts plant, inverter, window, limit and offset. Limits are 1–500. All monitoring windows are validation-only and at most seven days. Unsupported or reserved requests return the established public error envelope. Response schemas, nullable fields and provenance are defined in the generated OpenAPI document; sampling and aggregation rules are in [SCIENTIFIC_VISUALIZATIONS.md](SCIENTIFIC_VISUALIZATIONS.md).

All endpoints use `/api/v1`. Examples below use the authorized validation period. Plant timestamps are naive plant-clock values in ISO 8601 without `Z`; health timestamps are UTC. The source window is `[start,end)` and defaults to `2020-06-08T00:00:00` through `2020-06-13T00:00:00`. Requesting any reserved test time returns `403 RESERVED_PARTITION` before historical loading. Training history starts `2020-05-15T00:00:00`; time-series queries cannot cross the train/validation boundary.

**Actual reviewed values:** the default dashboard reports 21,120 validation observations, 10,010 monitoring-eligible observations, 2,143 unique signal-affected observations, 776 multiple-signal observations, 283 signal-specific persistent events, and 9,768 covered of 21,076 possible inverter intervals. Other numeric request examples in this document are illustrative inputs, not dataset measurements.

## Common fields and errors

Every analytical response includes `artifact_provenance`: `snapshot_id`, `edition` (`academic` or `synthetic_demo`), model version, policy version, `analysis_partition`, and nullable `model_training_partition`. Academic versions are `0.3.0` and `0.4.0-provisional`; public-demo versions have a `demo-` prefix and its snapshot ID also starts with `demo-`. The analysis partition is `train` or `validation` for historical rows, `validation` for the Phase 4 monitoring snapshot and derived energy/financial analytics, `interactive_input` for predictions and simulations, and `train_and_validation_metadata` for model and dataset metadata. For model catalog/details and interactive inference, `model_training_partition` is `train`; on unrelated responses it is `null`. Model catalog summaries and details also expose `training_partition: train` and `validation_metrics_partition: validation`. Dataset summary exposes `source_partitions: [train, validation]`. The model and policy versions identify the validated artifact snapshot; they do not imply that an interactive input belongs to either dataset partition. `request_id` is generated per request and returned in `X-Request-ID`. Public errors have this structure:

```json
{"error":{"code":"UNSUPPORTED_INPUT_DOMAIN","message":"One or more rows are outside the model contract","details":{"rows":[{"index":1,"feature":"IRRADIATION","reason":"outside_training_range"}]}},"request_id":"<generated UUID>"}
```

`404` means unknown plant, inverter, or model; `403` means reserved partition; `413` means body over the configured byte limit; `422` means invalid input, unsupported model domain, or non-finite scenario arithmetic; `503` means required artifacts are missing or invalid; `500` is a generic unexpected server error. Pydantic errors use `INVALID_REQUEST` and expose field locations and error types, not raw submitted values. No response contains NaN or Infinity.

## Metadata and inference

`GET /health` retains `status`, `service`, `version`, `environment`, `timestamp_utc`; Phase 7 implementation version is `0.7.0`. `GET /readiness` returns `status: ready` and validation checks, or `503` with `ARTIFACT_UNAVAILABLE`/`ARTIFACT_INVALID` and check details. `GET /plants`, `/plants/{plant_id}`, `/plants/{plant_id}/inverters?limit=50&offset=0` return the two known plants (`4135001`, `4136001`) and their reviewed inverter rosters. Unknown IDs return `404`.

`GET /models?plant_id=4135001` lists model IDs, types, objectives, versions, and selection flags. `GET /models/M1_plant_1_slr_observed` returns the ordered features, numeric intercept and coefficient object, fitted equation, training count and range, feature ranges, prediction policy, and overall and daytime MAE/MSE/RMSE/R². It also includes selection rationale and limitations. Observed-generation, operational-reference, mean-baseline, and zero-baseline objectives are distinct. R² is explained variance, not prediction accuracy; coefficients are not causal physical effects.

Illustrative single prediction request:

```json
{"plant_id":4135001,"model_id":"M1_plant_1_slr_observed","features":{"IRRADIATION":0.5}}
```

`POST /predict` returns `model_id`, `model_version`, `plant_id`, `training_objective`, `raw_prediction`, `applied_prediction`, `prediction_policy`, `applicability`, warnings, `unit: dataset_native_AC_POWER_per_reporting_inverter`, and provenance. Omit `model_id` for the plant's selected observed-generation model. Explicit M1–M4 and R1–R4 regression selection is supported; baselines are available for explanation but are not inference endpoints. Feature keys can arrive in any JSON object order; the server orders them by the registry contract. Unknown or extra keys, booleans, strings, non-finite values, out-of-range features, and R-model irradiation below its operational-reference training domain are rejected. Predictions use contemporaneous inputs and are not future forecasts.

`POST /predict/batch` uses the same envelope with `rows:[{...}]`, up to 500 nonempty rows. The response has `items:[{index,raw_prediction,applied_prediction,applicability,warnings}]` in input order. Validation is all-or-nothing, and errors identify row indexes. A single prediction and the corresponding batch row use the same inference service.

Illustrative simulator request:

```json
{"plant_id":4135001,"model_id":"M1_plant_1_slr_observed","baseline":{"IRRADIATION":0.4},"modified":{"IRRADIATION":0.5}}
```

`POST /simulator` returns baseline/modified applied predictions, absolute change, percentage change, equation, policy, warnings, and provenance. Percentage is `null` when `abs(baseline) <= 1e-9` native units. SLR accepts irradiation only; MLR accepts irradiation, ambient temperature, and module temperature. Both sets must be supported. Differences are regression responses, not guaranteed operational gains.

## Historical and monitoring reads

`GET /generation/timeseries?plant_id=4135001&resolution=hour&aggregation=sum_reporting_inverters&limit=500&offset=0` accepts optional `inverter_id`, `start`, and `end`. Resolutions are `15min`, `hour`, and `day`; aggregations are `sum_reporting_inverters` and `mean_inverter`. Only allowlisted `train.csv` or `validation.csv` are loaded. At each timestamp the service sums or averages **observed** inverter power. Hourly and daily power is the temporal mean of those timestamp powers, never the sum of successive readings. Each point includes expected and observed inverter/timestamp counts; missing buckets have `power_native:null`. Ordered points, `total`, `limit`, and `offset` support charts and pagination. These are reporting-inverter measurements, not verified whole-plant production or energy.

A history window spanning the train/validation boundary returns `422 INVALID_WINDOW` before either partition is loaded; request each partition separately. Mixed-partition rows are never labeled as a single partition.

`GET /monitoring/summary` accepts optional `plant_id`, `inverter_id`, `start`, and `end`. It returns observation, monitoring-eligible, statistical-threshold-eligible, and energy-endpoint-eligible counts, signal-specific counts, unique affected observations, multiple-signal observations, confirmed persistent events by signal, policy, and provenance. Denominators are recomputed from filtered rows. Signal counts overlap and must not be added to obtain unique affected observations.

`GET /monitoring/events` adds `signal`, `semantics=confirmed_within|overlaps`, `limit`, and `offset`. `confirmed_within` checks original confirmation timestamps. `overlaps` checks the original start/last-observed range. Returned event IDs and original timestamps never change; `began_before_window` and `overlap_duration_minutes` describe clipped views separately from original duration. These are signal-specific events, not unique equipment faults.

`GET /monitoring/availability` accepts the same plant, inverter, and window filters and returns expected slots, generation-present slots, merged-modeling-present slots, missing plant timestamps, missing inverter observations, missing weather, recorded zero generation, and coverage percentages. Missing observations are not zero generation or proven downtime.

## Energy and financial analytics

`GET /analytics/energy?plant_id=4135001` accepts an optional plant and aligned validation window. Only fully contained adjacent 15-minute intervals are used. Each plant result contains possible, covered, and excluded inverter intervals, eligible endpoint pairs, expected-grid and eligible-endpoint coverage, covered/excluded inverter-hours, plant clock-hours, native integrated reference deficit, statistical-associated and persistent-associated deficits, and unique persistent-event intervals. The last two deficit subsets overlap. A no-coverage result has status `unavailable_no_eligible_intervals` and `null` deficit, distinct from an eligible zero-deficit interval. A combined native total is qualified as bookkeeping across unverified plant scales.

`POST /analytics/financial` defaults to both plants with native-only mode and null physical or monetary values. It accepts distinct `plant_ids`, aligned `start`/`end`, and plant-keyed scenarios. Illustrative explicit request:

```json
{"plant_ids":[4135001,4136001],"scenarios":{"4135001":{"mode":"watt","tariff_per_kwh":8,"currency":"INR"},"4136001":{"mode":"watt","tariff_per_kwh":8,"currency":"INR"}},"start":"2020-06-08T00:00:00","end":"2020-06-13T00:00:00"}
```

Modes are `native`, `watt` (assumed 0.001 kW/native unit), `kilowatt` (assumed 1), and `custom` (explicit finite positive factor). Tariffs are optional finite nonnegative values; currencies are INR, USD, EUR, or GBP. Outputs contain each plant's server-derived native deficit, coverage, assumptions, factor, estimated kWh or null, hypothetical impact or null, and status. A combined physical result appears only with both supported plants, available deficits, explicit conversions, and matching tariffs/currencies. Non-finite arithmetic returns `422`. No plant tariff or physical native unit has been verified; no result is a verified loss or annual extrapolation.
`scenario_assumptions_are_hypothetical` is always `true`; `artifact_provenance.analysis_partition` is `validation`, identifying the server-side deficit source. The plant scenarios identify separate client-supplied assumptions.

`GET /dashboard/overview` combines artifact-derived plant and inverter counts, the validation window, monitoring counts, events by signal, energy coverage and plant-specific native totals, selected models, policy, limitations, and provenance. It is native-only by default. `GET /dataset/summary` describes source, authorized train/validation windows and row counts, plants, native-unit uncertainty, and the reserved-partition restriction; it does not expose reserved observations. Its `source_partitions` lists partitions served by API data endpoints. `modeling_rows` is the published Phase 2 manifest total, which also includes the reserved partition's aggregate row count; this metadata does not require reading reserved observations.

## Public synthetic demonstration edition

The `demo` profile retains all 24 request/response shapes. Its API accepts only `DEMO_`-prefixed model identifiers and returns fictional Aster/Boreal plant labels. `GET /dataset/summary` identifies the independently generated source and synthetic modeling counts; all responses declare `edition: synthetic_demo`. Both `GET /models` and the selected model IDs in plant/dashboard responses use the demo prefix. `GET /monitoring/calibration` retains separate training threshold and validation sensitivity provenance. The synthetic reserved period is rejected and absent from runtime files. Financial requests default to native-only estimates. The academic profile and its reviewed values above are distinct and remain local only. See [DEPLOYMENT.md](DEPLOYMENT.md).
