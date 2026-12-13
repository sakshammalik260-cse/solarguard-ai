# SolarGuard AI — Phase 3 Linear Regression Modeling

Phase 8 preparation freezes all twelve serialized predictors and their ordered features, coefficients, objectives, policies and fingerprints in [SCIENTIFIC_PROTOCOL.md](SCIENTIFIC_PROTOCOL.md). Published validation selection of M1/M3 and reference choices R1/R3 remain fixed; no held-out result may replace a production model without an independent future protocol.

## 1. Modeling Objective & Scope

Phase 3 develops reproducible Ordinary Least Squares (OLS) Linear Regression models to predict individual inverter-level `AC_POWER` (in dataset-native power units) from plant-level contemporaneous weather measurements, using **only** `data/processed/train.csv` for fitting and `data/processed/validation.csv` for comparison and selection.

- **Reserved Test Partition**: `data/processed/test.csv` (`21,076` rows) is strictly isolated and never loaded, parsed, or evaluated during Phase 3 (only its SHA-256 checksum is verified against `reports/preprocessing_manifest.json`). Note that Phase 2 already recorded basic row counts and split boundaries for all partitions in `reports/split_manifest.json`, so `test.csv` is described as *reserved for final evaluation* rather than completely unexamined structurally.
- **Individual Inverter vs. Total Plant Generation**: All predictors estimate single-inverter `AC_POWER` observations; they do not predict aggregate plant-wide summed power directly.

---

## 2. Mathematical Formulation (Ordinary Least Squares)

Let $y_i = \text{AC\_POWER}_i$ denote the observed inverter output, $x_{i,1} = \text{IRRADIATION}_i$, $x_{i,2} = \text{AMBIENT\_TEMPERATURE}_i$, and $x_{i,3} = \text{MODULE\_TEMPERATURE}_i$.

- **Simple Linear Regression (SLR)**:
  $$\hat{y}_i = \beta_0 + \beta_1 x_{i,1}$$
- **Multiple Linear Regression (MLR)**:
  $$\hat{y}_i = \beta_0 + \beta_1 x_{i,1} + \beta_2 x_{i,2} + \beta_3 x_{i,3}$$
- **Residual & Least-Squares Objective**:
  $$r_i = y_i - \hat{y}_i, \qquad \text{SSE}(\boldsymbol{\beta}) = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2, \qquad \hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$$

OLS parameters are solved via `sklearn.linear_model.LinearRegression(fit_intercept=True)`. Regression slopes quantify associative linear relationships in the May–June 2020 dataset and must **not** be interpreted as causal physical laws.

---

## 3. Prediction Features & Anti-Leakage Contracts

Enforced via `ml/preprocessing/schemas.py` and `ml/training/datasets.py`:

- **Simple LR Allowlist**: `("IRRADIATION",)`
- **Multiple LR Allowlist**: `("IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE")`
- **Target**: `"AC_POWER"`
- **Explicitly Excluded**: `DC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`, `IS_DAYTIME_ZERO_AC`, `DC_TO_AC_RATIO`, `INTERVAL_MINUTES`, `MISSING_INTERVAL_COUNT`, `CONTINUITY_STATUS`, `SPLIT`, timestamps, and identifiers. Plant IDs route requests to the corresponding plant model without entering numeric regression vectors.

---

## 4. Model Registry Inventory (`models/phase3/`)

Twelve predictors are trained per plant (`4135001` Plant 1; `4136001` Plant 2) and serialized via trusted local `joblib` with external full SHA-256 verification in `models/phase3/model_registry.json`. Checksum verification confirms integrity relative to the trusted local registry; it does **not** make externally obtained Joblib files safe to deserialize.

| Model ID | Plant | Type | Training Objective | Train Rows |
| :--- | :---: | :--- | :--- | ---: |
| `B1_plant_1_mean_baseline` | Plant 1 | Constant mean (`317.3405`) | `baseline` | 47,698 |
| `B2_plant_2_mean_baseline` | Plant 2 | Constant mean (`255.3020`) | `baseline` | 46,578 |
| `Z1_plant_1_zero_baseline` | Plant 1 | Constant zero (`0.0`) | `baseline` | 47,698 |
| `Z2_plant_2_zero_baseline` | Plant 2 | Constant zero (`0.0`) | `baseline` | 46,578 |
| `M1_plant_1_slr_observed` | Plant 1 | Simple Linear Regression | `observed_generation` | 47,698 |
| `M2_plant_1_mlr_observed` | Plant 1 | Multiple Linear Regression | `observed_generation` | 47,698 |
| `M3_plant_2_slr_observed` | Plant 2 | Simple Linear Regression | `observed_generation` | 46,578 |
| `M4_plant_2_mlr_observed` | Plant 2 | Multiple Linear Regression | `observed_generation` | 46,578 |
| `R1_plant_1_slr_operational_ref` | Plant 1 | Simple Linear Regression | `operational_reference` | 25,117 |
| `R2_plant_1_mlr_operational_ref` | Plant 1 | Multiple Linear Regression | `operational_reference` | 25,117 |
| `R3_plant_2_slr_operational_ref` | Plant 2 | Simple Linear Regression | `operational_reference` | 21,028 |
| `R4_plant_2_mlr_operational_ref` | Plant 2 | Multiple Linear Regression | `operational_reference` | 21,028 |

### Operational-Reference Modeling Caveat (`R1–R4`)

`R1–R4` are fitted on the filtered subset `IRRADIATION >= 0.01 AND AC_POWER > 0`. Conditioning on `AC_POWER > 0` alters the conditional expectation and introduces **target-conditioned selection bias**; therefore, `R1–R4` are never described as verified healthy-equipment models, never replace `M1–M4` as primary predictors, and emit explicit domain warnings when queried at `IRRADIATION < 0.01`.

### Positive Intercepts & Nighttime Behavior (`M1` & `M3`)

Because `M1_plant_1_slr_observed` (`intercept = +7.780675`) and `M3_plant_2_slr_observed` (`intercept = +30.121150`) have positive intercepts, both selected models produce positive predictions (`7.78` and `30.12` dataset-native power units, respectively) at `IRRADIATION == 0`, even under the `clip_zero` policy (`max(0, predicted)`). Nighttime zero-output rules are intentionally deferred to Phase 4 rather than altering Phase 3 model outputs post hoc.

---

## 5. Fitted Regression Equations (`reports/phase3/model_equations.json`)

- **`B1_plant_1_mean_baseline`**: `AC_POWER = 317.340496`
- **`B2_plant_2_mean_baseline`**: `AC_POWER = 255.302043`
- **`Z1_plant_1_zero_baseline`**: `AC_POWER = 0.000000`
- **`Z2_plant_2_zero_baseline`**: `AC_POWER = 0.000000`
- **`M1_plant_1_slr_observed`**: `AC_POWER = 7.780675 + 1281.148977 * IRRADIATION`
- **`M2_plant_1_mlr_observed`**: `AC_POWER = -29.735767 + 1197.462865 * IRRADIATION - 0.481998 * AMBIENT_TEMPERATURE + 2.195955 * MODULE_TEMPERATURE`
- **`M3_plant_2_slr_observed`**: `AC_POWER = 30.121150 + 911.228014 * IRRADIATION`
- **`M4_plant_2_mlr_observed`**: `AC_POWER = -171.769481 + 922.534689 * IRRADIATION + 10.249694 * AMBIENT_TEMPERATURE - 2.803339 * MODULE_TEMPERATURE`
- **`R1_plant_1_slr_operational_ref`**: `AC_POWER = 30.445509 + 1250.563825 * IRRADIATION`
- **`R2_plant_1_mlr_operational_ref`**: `AC_POWER = 12.451361 + 1196.024402 * IRRADIATION - 0.896730 * AMBIENT_TEMPERATURE + 1.650844 * MODULE_TEMPERATURE`
- **`R3_plant_2_slr_operational_ref`**: `AC_POWER = 34.314931 + 1211.460501 * IRRADIATION`
- **`R4_plant_2_mlr_operational_ref`**: `AC_POWER = -83.893646 + 1157.285430 * IRRADIATION + 3.228022 * AMBIENT_TEMPERATURE + 1.038924 * MODULE_TEMPERATURE`

---

## 6. Multicollinearity Diagnostics (`reports/phase3/multicollinearity_diagnostics.json`)

Computed on `train.csv` (`z`-score standardization using sample standard deviation `ddof=1`):

- **Plant 1 (`47,698` rows)**:
  - Correlations: `r(IRR, MOD) = 0.9607`, `r(AMB, MOD) = 0.8437`, `r(IRR, AMB) = 0.7074`
  - VIFs: `IRRADIATION = 24.9044`, `AMBIENT_TEMPERATURE = 6.6587`, `MODULE_TEMPERATURE = 43.1713`
  - Condition numbers: `raw_design_with_intercept = 692.56`, `standardized_design_with_intercept = 13.80`, `standardized_features_no_intercept = 13.80`
- **Plant 2 (`46,578` rows)**:
  - Correlations: `r(IRR, MOD) = 0.9467`, `r(AMB, MOD) = 0.8332`, `r(IRR, AMB) = 0.6467`
  - VIFs: `IRRADIATION = 26.4300`, `AMBIENT_TEMPERATURE = 8.9719`, `MODULE_TEMPERATURE = 50.2802`
  - Condition numbers: `raw_design_with_intercept = 718.03`, `standardized_design_with_intercept = 14.72`, `standardized_features_no_intercept = 14.72`

While unstandardized condition numbers (`692–718`) partly reflect variable scaling, the elevated VIFs (`24.9–50.3`) and standardized condition numbers (`13.8–14.7`) demonstrate genuine collinearity between irradiation and module temperature, explaining why temperature slopes shift signs between Plant 1 (`M2`) and Plant 2 (`M4`).

---

## 7. Reproducibility Commands (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe scripts\train_models.py
.\.venv\Scripts\python.exe scripts\evaluate_models.py
```

Running both commands preserves raw and processed SHA-256 hashes and reproduces identical equations, predictions, validation metrics, and model-selection outcomes.
