# SolarGuard AI — Data Dictionary

This dictionary documents every raw, merged, diagnostic, and contextual column produced in Phase 2 (`data/processed/*.csv`), along with native units, empirical unit uncertainties, and Phase 3 modeling eligibility.

---

## 1. Identifiers & Temporal Keys

| Column | Type | Source / Derivation | Native Units / Format | Model Role | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `DATE_TIME` | Timestamp | Parsed explicitly from raw `DATE_TIME` | `YYYY-MM-DD HH:MM:SS` (local plant clock, naive) | Context / Join & Split Key | Parsed via `%d-%m-%Y %H:%M` for `Plant_1_Generation_Data.csv` and `%Y-%m-%d %H:%M:%S` for the other three CSVs. |
| `PLANT_ID` | Integer (`int64`) | Raw generation & weather files | `4135001` (Plant 1), `4136001` (Plant 2) | Context / Join Key | Plant identifier used in `["PLANT_ID", "DATE_TIME"]` merge. |
| `INVERTER_ID` | String | Raw generation `SOURCE_KEY` | Alphanumeric ID (22 per plant) | Context | Renamed from `SOURCE_KEY` prior to merge to avoid collision with weather sensor ID. |
| `WEATHER_SOURCE_KEY` | String | Raw weather `SOURCE_KEY` | `HmiyD2TTLFNqkNe` (Plant 1), `iq8k7ZNt4Mwm3w0` (Plant 2) | Context | Plant-level weather station identifier (1 per plant). |

---

## 2. Raw Generation & Yield Columns

| Column | Type | Source / Derivation | Native Units & Uncertainty | Model Role | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AC_POWER` | Float | Raw generation CSV | **Dataset-native power units** (unconfirmed; observed max `1,410.95` in Plant 1 and `1,385.42` in Plant 2) | **Primary Target** | Retained in original scale; never rescaled or extrapolated across gaps. |
| `DC_POWER` | Float | Raw generation CSV | **Dataset-native power units** (unconfirmed; empirical `DC_POWER / AC_POWER` median ratio `10.2202` in Plant 1 vs `1.0220` in Plant 2) | **Forbidden Feature** | Excluded from regression inputs to prevent target leakage and cross-plant scaling ambiguity. |
| `DAILY_YIELD` | Float | Raw generation CSV | **Dataset-native cumulative daily energy units** | **Forbidden Feature** | Cumulative target-linked counter; exhibits midnight reset lag (`161` hour-`00` rows > 0 in Plant 1, `1,365` in Plant 2). |
| `TOTAL_YIELD` | Float | Raw generation CSV | **Dataset-native cumulative lifetime energy units** | **Forbidden Feature** | Scale differs across plants (`6.18M–7.85M` in Plant 1 vs `0–2.25B` with `563` zeros in Plant 2). |

---

## 3. Raw Weather Sensor Columns

| Column | Type | Source / Derivation | Native Units / Notes | Model Role | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `IRRADIATION` | Float | Raw weather CSV | Sensor-native solar irradiation units (`0.0` to `1.2217` in Plant 1; `0.0` to `1.0988` in Plant 2) | **Primary Feature (Simple & Multiple LR)** | Plant-level measurement shared across inverters at each `(PLANT_ID, DATE_TIME)`. |
| `AMBIENT_TEMPERATURE` | Float | Raw weather CSV | Sensor-native temperature units (observed `20.3985–35.2525` Plant 1; `20.9424–39.1816` Plant 2; likely °C, unconfirmed in source metadata) | **Primary Feature (Multiple LR)** | Plant-level sensor reading. |
| `MODULE_TEMPERATURE` | Float | Raw weather CSV | Sensor-native temperature units (observed `18.1404–65.5457` Plant 1; `20.2651–66.6360` Plant 2) | **Primary Feature (Multiple LR)** | Plant-level panel module temperature reading. |

---

## 4. Phase 2 Derived Diagnostic & Contextual Columns

All derived columns below are strictly **diagnostic or contextual metadata** and are excluded from Phase 3 linear regression input matrices unless explicitly authorized.

| Column | Type | Derivation | Purpose | Model Eligibility |
| :--- | :--- | :--- | :--- | :--- |
| `TEMP_DELTA` | Float | `MODULE_TEMPERATURE - AMBIENT_TEMPERATURE` | Diagnostic module heating indicator | Diagnostic only (not in primary SLR/MLR feature sets) |
| `IS_DAYTIME` | Boolean | `IRRADIATION > 0.0` | Initial positive-irradiation indicator for daytime vs. overall evaluation | Stratification / diagnostic only; see threshold limitation in `docs/PREPROCESSING.md` |
| `IS_DAYTIME_ZERO_AC` | Boolean | `(IRRADIATION > 0.0) & (AC_POWER == 0.0)` | Flags zero-output intervals under positive irradiation for underperformance analysis | **Forbidden** (target-derived) |
| `DC_TO_AC_RATIO` | Float (nullable) | `DC_POWER / AC_POWER` if `AC_POWER > 0` else `NaN` | Documents empirical scaling discrepancy (`~10.22` vs `~1.02`) | **Forbidden** (target-derived) |
| `INTERVAL_MINUTES` | Float (nullable) | Elapsed minutes since previous reading of same `(PLANT_ID, INVERTER_ID)` | Preserves actual temporal step (`15.0` nominal, `>15` on gaps, `NaN` on initial row) | **Forbidden** |
| `MISSING_INTERVAL_COUNT` | Integer (`int64`) | `0` if initial/nominal; `round(INTERVAL_MINUTES / 15) - 1` on gaps | Tracks consecutive missed 15-min slots without extrapolating power | **Forbidden** |
| `CONTINUITY_STATUS` | String | `"initial"`, `"nominal_15min"`, `"gap_detected"`, or `"irregular"` | Explicit measurement continuity status per inverter observation | **Forbidden** |
| `HOUR` | Integer (`int64`) | `DATE_TIME.hour` (`0–23`) | Hourly diurnal EDA grouping | Contextual metadata |
| `MINUTE` | Integer (`int64`) | `DATE_TIME.minute` (`0, 15, 30, 45`) | Intra-hour sampling verification | Contextual metadata |
| `DAY_OF_WEEK` | String | `DATE_TIME.day_name()` | Calendar EDA grouping | Contextual metadata |
| `DATE` | String | `YYYY-MM-DD` | Daily trend aggregation & visualization | Contextual metadata |
| `SPLIT` | String | `"train"`, `"validation"`, or `"test"` | Common midnight-aligned chronological partition label | **Forbidden** (partition label) |
