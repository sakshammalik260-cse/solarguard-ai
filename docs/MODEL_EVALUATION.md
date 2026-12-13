# SolarGuard AI — Phase 3 Validation Evaluation & Selection

The Phase 8 pre-test protocol preserves these population and metric definitions for a future separately authorized reserved-test comparison. See [SCIENTIFIC_PROTOCOL.md](SCIENTIFIC_PROTOCOL.md) and [VALIDATION.md](VALIDATION.md). No test-derived performance is available in the preparation stage.

## 1. Validation Methodology & Metrics

All 12 serialized models were evaluated strictly on `data/processed/validation.csv` (`21,120` total rows = `10,560` Plant 1 + `10,560` Plant 2; `2020-06-08` to `2020-06-12`) across four fixed populations plus a separately labeled conditional active-generation population:

- `all_eligible`: `n = 10,560` per plant (`47.51%` zeros Plant 1; `51.41%` zeros Plant 2)
- `irr_gt_0` (`IRRADIATION > 0`): `n = 5,786` Plant 1 (`4.20%` zeros); `n = 6,182` Plant 2 (`17.00%` zeros)
- `irr_ge_0.01` (`IRRADIATION >= 0.01`, primary daytime benchmark): `n = 5,390` per plant (`0.02%` zeros Plant 1; `9.15%` zeros Plant 2)
- `irr_ge_0.05` (`IRRADIATION >= 0.05`): `n = 5,038` Plant 1 (`0.02%` zeros); `n = 4,972` Plant 2 (`9.90%` zeros)

Residuals are defined as $r_i = y_i - \hat{y}_i$ (`observed - predicted`). `MAPE` is excluded due to zero-power intervals, and undefined metrics (such as zero-variance `R²`) serialize as JSON `null`. **R² represents explained target variation, not percentage prediction accuracy.** The dataset contains **no verified equipment-fault labels**, and negative residuals indicate overprediction relative to observed power rather than confirmed equipment failure. All power metrics are reported in **dataset-native units**.

---

## 2. Validation Results Summary (`clip_zero` Policy)

| Model ID | Objective | Overall MAE | Overall RMSE | Overall R² | Daytime (`>=0.01`) MAE | Daytime (`>=0.01`) RMSE | Daytime (`>=0.01`) R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_plant_1_mean_baseline` | baseline | 329.0718 | 370.7812 | -0.0077 | 340.5873 | 415.8315 | -0.5033 |
| `Z1_plant_1_zero_baseline` | baseline | 284.9173 | 466.4819 | -0.5950 | 557.9423 | 652.9366 | -2.7063 |
| **`M1_plant_1_slr_observed`** | **observed** | **25.9861** | **42.3459** | **0.9869** | **43.3421** | **58.7637** | **0.9700** |
| `M2_plant_1_mlr_observed` | observed | 25.2755 | 42.8844 | 0.9865 | 44.2104 | 59.7321 | 0.9690 |
| `R1_plant_1_slr_operational_ref` | op_ref | 36.7326 | 45.7651 | 0.9846 | 42.6656 | 56.6405 | 0.9721 |
| `R2_plant_1_mlr_operational_ref` | op_ref | 35.0719 | 44.9664 | 0.9852 | 42.9915 | 57.1828 | 0.9716 |
| `B2_plant_2_mean_baseline` | baseline | 271.9198 | 319.2812 | -0.0173 | 288.1904 | 370.6300 | -0.2398 |
| `Z2_plant_2_zero_baseline` | baseline | 213.6740 | 381.9217 | -0.4556 | 418.2954 | 534.5754 | -1.5792 |
| **`M3_plant_2_slr_observed`** | **observed** | **113.0317** | **200.6332** | **0.5983** | **192.5933** | **279.2767** | **0.2961** |
| `M4_plant_2_mlr_observed` | observed | 108.0606 | 200.2201 | 0.5999 | 196.4108 | 279.5593 | 0.2946 |
| `R3_plant_2_slr_operational_ref` | op_ref | 92.1021 | 224.1244 | 0.4987 | 147.4683 | 311.8958 | 0.1220 |
| `R4_plant_2_mlr_operational_ref` | op_ref | 85.6614 | 222.8208 | 0.5045 | 148.1723 | 311.1658 | 0.1261 |

- **Zero-Power Diagnostic Lesson**: `Z1` and `Z2` beat `B1` and `B2` on overall MAE (`284.92 < 329.07`; `213.67 < 271.92`) solely because ~47.5–51.4% of rows occur at zero output, yet perform catastrophically during daytime (`RMSE = 652.94` and `534.58`).
- **Operational-Reference Contrast**: On the conditional active-generation validation slice (`IRRADIATION >= 0.01 & AC_POWER > 0`), `R3` achieves RMSE `113.2062` (vs. `178.5966` for `M3`), but across all daytime Plant 2 rows (`irr_ge_0.01`, which includes `493` zero-AC rows), `R3` has higher error (`RMSE = 311.90`, signed bias `-79.61`) than `M3` (`RMSE = 279.28`, signed bias `+39.47`).

---

## 3. Raw vs. Clipped (`clip_zero`) Policy Comparison

- `M1`, `M2`, `M3`, and `R1–R4` produced **0** negative raw predictions on `validation.csv`.
- `M4_plant_2_mlr_observed` produced **`198`** negative raw predictions (`1.875%` of `10,560` rows; `176` at `IRRADIATION == 0`, min `-2.0970`, mean negative magnitude `1.1092`). Clipping (`clip_zero`) improved overall MAE slightly (`108.0813` → `108.0606`) with identical daytime metrics and is adopted as the default deployment policy without altering fitted OLS equations.

---

## 4. Deterministic Model Selection (`reports/phase3/model_selection.json`)

Using the pre-specified 4-step validation rule (`clip_zero` policy, `1.0%` parsimony tolerance):

- **Plant 1 Selected**: **`M1_plant_1_slr_observed`** (`Simple Linear Regression`, `clip_zero`). Both `M1` and `M2` beat baseline `B1`, and `M1` achieved strictly lower daytime (`IRRADIATION >= 0.01`) RMSE (`58.7637` vs. `59.7321`) under the approved selection methodology. Multiple Linear Regression (`M2`) remains an important experimental comparison for temperature-sensitivity and multicollinearity analysis.
- **Plant 2 Selected**: **`M3_plant_2_slr_observed`** (`Simple Linear Regression`, `clip_zero`). Both `M3` and `M4` beat baseline `B2`, and `M3` achieved strictly lower daytime (`IRRADIATION >= 0.01`) RMSE (`279.2767` vs. `279.5593`) under the approved selection methodology. Multiple Linear Regression (`M4`) remains an important experimental comparison.
- **Selection explanation correction (Phase 4 review)**: M1 and M3 have lower *daytime RMSE* than M2 and M4, respectively, while M2 and M4 have lower *overall MAE*. The selection algorithm and selected models have not changed. The ignored `model_selection.json` explanation was regenerated from existing validation reports without refitting production models.
- **Positive-Intercept Note**: Both `M1` (`intercept = +7.780675`) and `M3` (`intercept = +30.121150`) have positive intercepts and therefore produce positive predictions (`7.78` and `30.12` native units) at `IRRADIATION == 0` under `clip_zero`; Phase 4 monitoring excludes zero-irradiation rows from underperformance alerts without changing either fitted equation.
- **Flagged Limitations**: The validation period spans only five days (`2020-06-08`–`2020-06-12`), and Plant 2 exhibits `9.15%` zero-AC rows at `IRRADIATION >= 0.01` (`493` rows, averaging `-720.81` residual on zero-output intervals, while daytime mean signed residual across all `5,390` rows is `+39.47`).

---

## 5. Residual & Per-Inverter Feasibility Findings

- **Residual Patterns**: Both plants show heteroscedasticity (residual spread increases with `IRRADIATION` and predicted `AC_POWER`). Plant 2 daytime residuals are strongly left-skewed (`skewness = -1.9221`, `p05 = -730.39`) driven by zero-output intervals under sunlight. Negative residuals indicate model overprediction relative to observed output, **not** confirmed equipment faults.
- **Per-Inverter Feasibility (`reports/phase3/per_inverter_feasibility.json`)**: Evaluated across all `44` inverters (each inverter has **`480` total validation observations**, while the daytime-filtered `IRRADIATION >= 0.01` subset contains **`245` observations per inverter**). This supplementary experiment does not establish universal superiority or inferiority over plant-specific models:
  - **Plant 1**: `15/22` inverters improve with per-inverter SLR (pooled daytime RMSE `55.90` vs. `58.76` for `M1`; median improvement `+2.56`).
  - **Plant 2**: `13/22` improve with per-inverter SLR (`16/22` with MLR; pooled daytime RMSE `257.67` SLR / `257.81` MLR vs. `279.28` for `M3`), but several inverters deteriorate sharply (`-28.90` on `81aHJ1q11NBPMrL`, `-36.14` on `xoJJ8DcxJEcupym`), supporting keeping plant-level models (`M1`, `M3`) as primary predictors rather than serializing 44 per-inverter artifacts.

---

## 6. Integration Roadmap (Phases 4–5)

- **Phase 4**: Consume `SolarPowerPredictor` and `models/phase3/model_registry.json` to compute residual-based potential underperformance indicators and interval-aware energy/financial estimates (using `INTERVAL_MINUTES` from Phase 2).
- **Phase 5**: Expose validated FastAPI prediction and comparison endpoints backed by `SolarPowerPredictor`.
