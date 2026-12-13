# Phase 4 Monitoring — v0.4.0

The Phase 8 pre-test freeze records this provisional policy and all eight exact plant/bin thresholds in [SCIENTIFIC_PROTOCOL.md](SCIENTIFIC_PROTOCOL.md). A future authorized reserved-test run will reuse these artifacts without calibration or policy tuning. Signal counts remain potential-underperformance descriptions, not fault detection accuracy.

## Scope and models

Phase 4 analyzes inverter observations in the five-day validation window, June 8–12, 2020. `M1`/`M3` remain the observed-generation predictors and `R1`/`R3` are separate operational-reference predictors for Plants 1/2. The reference models were trained on `IRRADIATION >= 0.01` and `AC_POWER > 0`; this target-conditioned population does **not** establish healthy equipment or maximum possible output. `R2`/`R4` remain supplementary comparisons. No equipment-fault labels exist.

The approved provisional policy is minimum irradiation `0.05` in dataset-native units, lower-tail residual quantile `0.05`, and three consecutive observations for persistence. The runner compares cutoffs `0.01`, `0.05`, `0.10`, `0.20`; quantiles `0.025`, `0.05`, `0.10`; and persistence minima `2`, `3`, `4`. These choices are not optimized against verified fault labels.

## Definitions and precedence

- Observed residual: actual AC power minus `clip_zero` M1/M3 prediction.
- Reference residual: actual AC power minus R1/R3 prediction.
- Positive reference deficit: `max(0, reference prediction - actual AC power)`.
- Relative reference gap: `100 * deficit / reference prediction` when the reference prediction exceeds the training-derived denominator floor. This is a **model-relative gap**, not panel efficiency.

Invalid or non-finite inputs are unsupported. Zero irradiation is excluded as nighttime **before** checking the operational-reference range; the positive fitted intercepts are unchanged. Positive irradiation below the chosen cutoff is low irradiation. Otherwise both model input ranges must support the row. Calibration evidence and the positive denominator are checked separately. `prediction_applicability`, `monitoring_eligible`, `eligibility_reason`, `energy_eligible_endpoint`, warnings, and final `status` are distinct fields. Missing rows appear in `availability_grid.csv`, never as fabricated zero-power measurements.

Statistical deviation is a strict breach of the calibrated lower-tail reference residual threshold **and** an absolute deficit of at least `0.05 * median positive reference prediction` in its training calibration bin **and** a relative gap of at least 10%. The denominator floor is `max(1e-9, 0.01 * that median)`. The 10% floor is an engineering scenario threshold; it is not a measured fault probability. An independent reference-gap indicator uses the absolute and relative floors without requiring a statistical breach. An independent zero-output indicator records actual zero AC power during supported eligible irradiation. The latter two signals remain available when a statistical bin has inadequate calibration evidence, provided their own inputs are supported.

## Chronological calibration

Temporary in-memory simple regressions fit through May 28 and score May 29–June 1; fit through June 1 and score June 2–4; and fit through June 4 and score June 5–7. All dates are in 2020 and use naive local plant-clock timestamps. Fitting is strictly earlier than scoring. Operational-reference fitting retains `IRRADIATION >= 0.01 & AC_POWER > 0`. Scored rows outside each temporary reference model's irradiation training range are excluded from thresholds. Production artifacts and coefficients are untouched.

The primary threshold is the empirical lower-tail quantile of **all eligible** scored reference residuals, including observed zero power. `numpy.quantile(method="linear")` interpolates order statistics; a row breaches only when `residual < threshold`, so equality does not breach. Positive-output-only quantiles are diagnostics. A bin requires at least 200 rows, 20 timestamps, and three days. Sparse bins pool nearest adjacent bins, choosing lower irradiation first at equal distance; inadequate pooled bins return `insufficient_evidence`. These are engineering minimums, not proof of statistical reliability. Median and median absolute deviation (MAD) are reported without assuming normal residuals. Temporary-model thresholds are applied to full-training production models, a calibration-transfer limitation.

The broad `>=0.20` bin merits review: training-only scored residual MAD at `0.20–0.50` versus `>=0.50` is approximately `27.48` versus `88.91` native units in Plant 2 (`3,226` and `4,192` observations). The current provisional policy retains the approved broad bin; a split should be reviewed before changing the default. Its Plant 2 5th-percentile threshold is about `-1037.93`, versus a positive-output conditional threshold about `-309.37`. Historical operating interruptions can therefore mask statistical deviations. The independent gap and zero-output signals make that limitation visible.

Applying the positive-output conditional thresholds to the same all-eligible validation population produces 939 statistical-deviation rows, versus 427 under the primary all-eligible thresholds. Reference-gap and zero-output counts remain 2,143 and 493 because those signals do not depend on the residual quantile. This is a sensitivity analysis, not a recommended replacement calibration: positive-output conditioning excludes historical zero-output behavior.

## Persistent events and recommendations

Each `(PLANT_ID, INVERTER_ID, signal)` stream is processed separately. A run continues only across exactly 15-minute nominal continuity with both observations supported and flagged. Missing, ineligible, unsupported, or unflagged observations and analysis boundaries break runs. With a minimum of three, confirmation occurs **when the third observation arrives**. The event ledger retrospectively records its start, confirmation and final observation, `(count - 1) * 15` elapsed minutes, deficits, model, and termination reason. Earlier observations are not labeled as real-time confirmed alerts. Multiple signals can overlap; they do not multiply the same energy interval.

Recommendation templates cite event, zero-output, missing-observation, or unsupported-input evidence and suggest log, telemetry, operating-condition, or applicability inspection. They do not diagnose dust, shading, damage, or failure.

## Validation findings and use

The recorded provisional validation run contains 21,120 modeling observations; 10,010 are eligible (`47.40%`), 9,152 have zero irradiation, and 1,958 are below the `0.05` cutoff. There are 427 statistical-deviation rows, 2,143 reference-gap indicator rows, and 493 eligible zero-output rows. The persistence ledger contains 283 signal-specific events: 32 statistical, 216 reference-gap, and 35 zero-output. These are overlapping monitoring indicators, **not counts of proven faults**. Plant 2 contributes 492 of the eligible zero-output rows. See the ignored `reports/phase4/` files for exact sensitivity tables and evidence.

`plant_summary.json` separately reports unique observations affected by at least one signal and observations affected by multiple signals. `energy_deficit_summary.json` reports unique inverter intervals associated with persistent events. Signal counts and their associated deficit totals overlap; they must not be added as independent incidents or independent energy components.

`reference_model_sensitivity.json` preserves the existing Phase 3 validation comparisons for R1/R2 and R3/R4. R1 has lower Plant 1 daytime RMSE (`56.64` versus `57.18`). R3 has lower Plant 2 active-output RMSE (`113.21` versus `113.92`), while R4 has slightly lower all-daytime RMSE (`311.17` versus `311.90`). These differences do not remove target-conditioned selection bias.

Run from the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase4_monitoring.py
```

The runner restricts its analysis window to the validation partition. It hashes the reserved test CSV but never parses or evaluates its feature or target values. Generated reports and figures remain Git-ignored. Do not use validation results as annual savings estimates or classification accuracy claims.
