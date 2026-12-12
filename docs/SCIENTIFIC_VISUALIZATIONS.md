# Scientific visualizations and populations

All historical chart timestamps are naive plant-clock values. No browser timezone conversion is applied. Null means an unavailable value; a missing observation is never treated as measured zero. Charts use dataset-native AC power, whose physical unit is unconfirmed.

## Matched actual and predicted power

`/monitoring/timeseries` uses one population: validation rows where actual AC power, the selected observed-generation prediction and the operational-reference prediction all exist. The same contributing rows feed all three curves. The response reports contributing and expected inverter-slot counts for each bucket and full-window totals. At 15 minutes, plant-level power sums reporting inverters. At hourly or daily resolution, it first combines inverters at each timestamp, then **averages power over timestamps**; it never sums successive power measurements into energy. Empty buckets return three nulls. Reference predictions are target-conditioned model responses, not verified maximum achievable output.

## Regression observations

`/models/{model_id}/observations` uses authorized train or validation rows for the chosen plant, with finite target/features within the model's recorded training ranges. Operational-reference samples also require the model's supported irradiation domain. After timestamp/inverter ordering, evenly spaced deterministic indices select up to the requested limit, including both endpoints when possible. There is no error-based or output-based selection. The response reports the original eligible count, sample count, method and source partition; `evaluation_partition` is validation only for validation samples and null for training samples. Raw predictions are evaluated from the verified linear coefficients; applied predictions use the published zero-clipping policy. SLR plots measured irradiation/output points beside its raw fitted line, including negative raw values where present. The separate model-generated curve explicitly shows raw and zero-clipped applied responses. MLR uses measured-versus-applied-predicted points; its fixed-feature response curve remains a separate generated visualization. The illustrative OLS playground has no relation to these measured points.

## Residuals and calibration

`/monitoring/residuals` samples validation rows with an available selected residual, using the same deterministic timestamp/inverter ordering. Signed residual is measured minus predicted; negative values indicate measured output below the selected model. Positive reference deficit is a different nonnegative quantity. Only reference residual responses include the calibrated reference threshold. The zero line is shown for either residual type. Heteroscedasticity, correlated inverter observations, Plant 2 historical zero-output masking, and lack of verified faults constrain interpretation.

`/monitoring/calibration` reads approved training-derived thresholds and separate **validation-derived** sensitivity reports. The response labels each source partition, with mixed metadata provenance. Irradiation-bin thresholds, positive-output conditional diagnostics, counts, timestamps, calendar days, denominator floors and absolute deficit floors are reported without recalculation. Sensitivity summaries are **all-plant**, even when plant bins are filtered. The conditional threshold is diagnostic and does not establish a healthy-equipment reference. Raw calibration residual distributions were not retained and cannot be plotted honestly.

## Availability

`/monitoring/availability-grid` returns actual expected-slot classifications with generation, weather and merged-row flags. Missing plant timestamps, missing inverter reports, missing weather and recorded zero generation remain distinct. The UI shows a status strip for the current 50-row page and a detailed paginated table; page-level rows are not presented as whole-window percentages. Monitoring signals indicate potential underperformance, not confirmed equipment faults. Financial scenarios retain native-only defaults and require explicit conversion and tariff assumptions before hypothetical money is shown.
