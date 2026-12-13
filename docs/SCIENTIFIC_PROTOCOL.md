# Phase 8 scientific protocol — pre-evaluation freeze

This protocol is prepared from published commit `ee38afa18052ca3df89af57ffb3a801ca8e6650c` (`v0.7.0`). The machine-readable companion is `scientific_protocol_v0.8.0.json`; its SHA-256 is in `scientific_protocol_v0.8.0.sha256`. Both are retained only in the owner's local academic workspace because the JSON contains fitted academic coefficients and calibration values. They are excluded from the public demo release candidate and must not be staged or uploaded without a documented rights decision. Dataset and model fingerprints come from published manifests and are rechecked against file bytes. The Phase 8 runner has not parsed `test.csv` or evaluated held-out models.

**Partition-access disclosure:** The pre-existing `tests/test_preprocessing_integration.py` was included in two full-suite runs during Phase 8 preparation. It reruns preprocessing on real raw CSVs and parses a merged file containing reserved-calendar observations. This conflicts with the project's explicit no-parsing gate. No held-out model, monitoring, energy or financial evaluation was performed, and no reserved observation values were included in this protocol. Nevertheless, this cannot be represented as a clean pre-access freeze. The owner reviewed the deviation and conditionally authorized evaluation, but the required owner-created approval file is absent. Future restricted suites exclude that test.

## Fixed populations, models and metrics

The chronological, timestamp-isolated partitions are training `[2020-05-15, 2020-06-08)`, validation `[2020-06-08, 2020-06-13)` and reserved test `[2020-06-13, 2020-06-18)`, in naive plant-clock time. Published row counts are 94,276, 21,120 and 21,076. Events and energy intervals stop at partition boundaries. Only a separately approved run may load the reserved CSV.

All twelve serialized predictors remain fixed: B1/B2 mean baselines, Z1/Z2 zero baselines, M1–M4 observed-generation regressions and R1–R4 operational-reference regressions. M1 (`M1_plant_1_slr_observed`) and M3 (`M3_plant_2_slr_observed`) remain the primary models; R1/R3 remain the monitoring references. M2/M4 and R2/R4 remain comparisons. Every model's ordered features, intercept, coefficients, objective, policy, model hash and validation-selection rationale are in the JSON manifest. No model fitting, replacement selection or threshold calibration is permitted after this freeze.

For each model and plant, calculate both raw and zero-clipped predictions on the same five Phase 3 populations: all eligible rows; `IRRADIATION > 0`; `IRRADIATION >= 0.01`; `IRRADIATION >= 0.05`; and the explicitly secondary, target-conditioned `IRRADIATION >= 0.01 and AC_POWER > 0`. Report sample count, MAE, MSE, RMSE, R² and mean signed residual (`actual - predicted`). MSE divides by `n`; R² is `1-SSE/SST` and is null for fewer than two rows or zero SST. R² is not percentage accuracy. Keep plants and native scales separate. Training-set descriptive evaluation, published validation performance and held-out test performance have distinct labels.

The predeclared generalization comparison is test minus validation for each matching model, policy, population and metric. Relative difference is `100 × (test - validation) / abs(validation)` when the validation denominator is nonzero. Baseline-relative RMSE improvement is `100 × (mean-baseline RMSE - model RMSE) / mean-baseline RMSE` when the baseline denominator is nonzero. Compare residual median, 5th/95th percentiles and mean; feature-domain coverage; zero-output share; and descriptive per-day and per-inverter metrics. There is no favorable performance cutoff or uncertainty interval predeclared. Inverter observations share timestamps and weather, so row-level independence must not be assumed.

## Frozen provisional monitoring policy

Irradiation cutoff is `0.05`, lower-tail quantile `0.05` (linear interpolation, strict residual breach), persistence is three consecutive nominal 15-minute observations, and relative reference-gap floor is `10%`. Absolute deficit floor is `0.05 ×` the positive reference-prediction median in the scored training bin. Denominator floor is `max(1e-9, 0.01 ×` that median`)`. Calibration minimums are 200 observations, 20 timestamps and three days. The left-closed irradiation bins are `[0.01,0.05)`, `[0.05,0.10)`, `[0.10,0.20)` and `[0.20,+∞)`. The approved training calibration includes zero-output rows. Positive-output-only thresholds are diagnostic and do not establish healthy-equipment ground truth.

| Plant | Bin | Frozen signed residual threshold | Absolute floor | Denominator floor |
| --- | --- | ---: | ---: | ---: |
| 4135001 | b01_05 | -31.879551020879887 | 3.312360755273997 | 0.6624721510547994 |
| 4135001 | b05_10 | -32.997904450380204 | 5.853912762767436 | 1.1707825525534872 |
| 4135001 | b10_20 | -36.352737650568834 | 10.198255772754933 | 2.039651154550987 |
| 4135001 | b20_plus | -112.959773677008 | 35.10863022148265 | 7.021726044296529 |
| 4136001 | b01_05 | -33.4455936490194 | 3.3356596225756854 | 0.667131924515137 |
| 4136001 | b05_10 | -27.92875420193718 | 5.872737334099678 | 1.1745474668199354 |
| 4136001 | b10_20 | -27.701087521058533 | 10.198940916025593 | 2.039788183205119 |
| 4136001 | b20_plus | -1037.9281146574924 | 36.24589671992621 | 7.249179343985242 |

The JSON manifest retains exact calibration sample counts, distinct timestamps, days, pooled bins and fold boundaries for every threshold. Plant 2's broad high-irradiation bin and historical zeros can mask statistical deviations. A scientifically improved policy would require separately planned evaluation data; it cannot replace this frozen policy after viewing the reserved test.

## Monitoring, availability, energy and money

Evaluate eligibility, the independent statistical/reference-gap/zero-output signals, unique and multiply flagged observations, signal-specific persistent events, original confirmation times and durations. Runs break on missing, ineligible, unsupported, unflagged or non-contiguous slots. These are potential underperformance indicators, not fault classifications; there are no verified fault labels, so accuracy, precision, recall, F1 and false-positive rate are inapplicable.

Expected coverage uses the known inverter roster and 15-minute grid. Distinguish observed generation, recorded zero, missing plant timestamp, missing inverter observation and missing weather; a missing record is not zero generation. Integrate positive reference deficits once per inverter interval by the trapezoid rule only when both endpoints are eligible, exactly 15 minutes apart and nominally continuous inside the partition. Do not sum overlapping signal-associated deficits. Default results are native power-unit-hours; physical kWh and money require explicit plant conversion and tariff assumptions with compatible currency/tariff for a combined financial scenario. No annual extrapolation is allowed.

The synthetic fixture 400/600 native deficit endpoints over 15 minutes gives 125 native unit-hours. Assuming one native unit is one watt gives 0.125 kWh; an assumed INR 8/kWh gives hypothetical INR 1. These are arithmetic checks, not plant measurements.

## Interpretation limits

The dataset is short; validation and reserved test each span five days. Inverter observations are correlated. There are no verified fault labels, physical AC power units or plant tariffs. Operational-reference fitting conditions on positive target output and has selection bias. Plant 2 historical zero output can mask residual alerts, and residual spread varies with irradiation. Seasonal generalization is unestablished. Contemporaneous weather-based predictions are not future forecasts.
