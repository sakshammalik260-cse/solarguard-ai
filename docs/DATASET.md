# SolarGuard AI — Dataset Reference (`data/raw/`)

## 1. Provenance & Licensing

- **Dataset Name**: Solar Power Generation Data
- **Author / Maintainer**: Ani Kannal
- **Source URL**: https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
- **Acquisition**: Pre-downloaded locally into `data/raw/` prior to Phase 1 initialization.
- **License**: Authoritative licensing terms are published on the Kaggle dataset page linked above. Verify and cite the Kaggle dataset license terms directly when distributing or publishing derived artifacts.
- **Immutability Policy**: Files inside `data/raw/` are strictly read-only source inputs. Never overwrite, rename, re-encode, or modify them in place.

---

## 2. Verified File Integrity & Record Counts

All four files were verified in read-only mode during Phase 1 initialization. Despite Windows Explorer displaying `.csv` files under local file-association labels (such as Microsoft Excel / XLS Worksheet), byte-level inspection confirmed that all four files are genuine UTF-8 comma-separated text files (`DATE_TIME,...` headers) with zero malformed rows.

| File Name | Size (Bytes) | Data Rows | Columns | `PLANT_ID` | Unique `SOURCE_KEY` | Timestamp Format | SHA-256 Checksum |
| :--- | ---: | ---: | ---: | :---: | ---: | :--- | :--- |
| `Plant_1_Generation_Data.csv` | 4,839,076 | 68,778 | 7 | `4135001` | 22 (inverters) | `DD-MM-YYYY HH:MM` (e.g. `15-05-2020 00:00`) | `882F75F1C295946633617646CC92343DDB6FB821A2546C82F7E5CC737A13624E` |
| `Plant_1_Weather_Sensor_Data.csv` | 287,847 | 3,182 | 6 | `4135001` | 1 (weather sensor) | `YYYY-MM-DD HH:MM:SS` (e.g. `2020-05-15 00:00:00`) | `91325041328745C288CB809AEBD8B1B59CDE54284500902EAD1FB393499D6806` |
| `Plant_2_Generation_Data.csv` | 5,805,157 | 67,698 | 7 | `4136001` | 22 (inverters) | `YYYY-MM-DD HH:MM:SS` (e.g. `2020-05-15 00:00:00`) | `9B735E9278774D4D1DD4601047315EF50B3793244D892446F6AABF4FAE63BD37` |
| `Plant_2_Weather_Sensor_Data.csv` | 301,443 | 3,259 | 6 | `4136001` | 1 (weather sensor) | `YYYY-MM-DD HH:MM:SS` (e.g. `2020-05-15 00:00:00`) | `CAFD80885A51B88521B3301CFFA4E4F013E2516FCB3478B439A81855EDAC3A64` |

- **Total Verified Data Rows**: **142,917** (`68,778 + 3,182 + 67,698 + 3,259`)

---

## 3. Verified Schemas

### Generation Data (`Plant_1_Generation_Data.csv`, `Plant_2_Generation_Data.csv`)

Granularity: **Inverter-level** readings per timestamp.

| Column | Observed Example | Description (To Be Audited Further in Phase 2) |
| :--- | :--- | :--- |
| `DATE_TIME` | `15-05-2020 00:00` (Plant 1) / `2020-05-15 00:00:00` (Plant 2) | Observation timestamp |
| `PLANT_ID` | `4135001` / `4136001` | Plant identifier |
| `SOURCE_KEY` | `1BY6WEcLGh8j5v7` | Inverter identifier |
| `DC_POWER` | `0` | Direct current power reading |
| `AC_POWER` | `0` | Alternating current power output |
| `DAILY_YIELD` | `0` / `9425` | Cumulative daily energy yield |
| `TOTAL_YIELD` | `6259559` | Cumulative total energy yield |

### Weather Sensor Data (`Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Weather_Sensor_Data.csv`)

Granularity: **Plant-level** environmental sensor readings per timestamp.

| Column | Observed Example | Description (To Be Audited Further in Phase 2) |
| :--- | :--- | :--- |
| `DATE_TIME` | `2020-05-15 00:00:00` | Observation timestamp |
| `PLANT_ID` | `4135001` / `4136001` | Plant identifier |
| `SOURCE_KEY` | `HmiyD2TTLFNqkNe` / `iq8k7ZNt4Mwm3w0` | Weather sensor station identifier |
| `AMBIENT_TEMPERATURE` | `25.184316133333333` | Ambient air temperature |
| `MODULE_TEMPERATURE` | `22.8575074` | Solar panel module temperature |
| `IRRADIATION` | `0` | Solar irradiation sensor measurement |

---

## 4. Phase 2 Notes & Known Dataset Quirks

1. **Timestamp format mismatch**: `Plant_1_Generation_Data.csv` uses `DD-MM-YYYY HH:MM`, whereas `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, and `Plant_2_Weather_Sensor_Data.csv` use `YYYY-MM-DD HH:MM:SS`. Explicit format parsing (`format="%d-%m-%Y %H:%M"` vs ISO format) is required in Phase 2 to prevent day/month swapping or parsing failures.
2. **Join granularity**: Generation rows are per inverter (`SOURCE_KEY`), while weather rows are per plant (`PLANT_ID`). Joining must align normalized `DATE_TIME` and `PLANT_ID` without dropping or duplicating mismatches silently.
3. **Measurement units & scale differences**: Plant 1 and Plant 2 `DC_POWER` scales and sensor units must be verified explicitly during Phase 2 EDA (never assumed identical).
4. **Chronological splitting**: Multiple inverters share each timestamp, so train/validation/test splits in Phase 3 must group by timestamp chronologically to avoid data leakage.
