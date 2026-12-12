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

## 4. Phase 2 Audit Findings & Dataset Quirks

1. **Timestamp format mismatch**: `Plant_1_Generation_Data.csv` uses `DD-MM-YYYY HH:MM`, whereas `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, and `Plant_2_Weather_Sensor_Data.csv` use `YYYY-MM-DD HH:MM:SS`. Explicit format parsing (`format="%d-%m-%Y %H:%M"` vs `%Y-%m-%d %H:%M:%S`) is enforced in `ml/preprocessing/loader.py`.
2. **Calendar window & missing intervals**: Both plants cover `2020-05-15 00:00:00` to `2020-06-17 23:45:00` (`3,264` expected 15-minute slots). Plant 1 generation has `106` missing plant slots (`3,158` present) and weather has `82` missing slots (`3,182` present). Plant 2 generation and weather each have `5` missing slots (`3,259` present). Inverter completeness varies from `3,104–3,155` rows in Plant 1 and `2,355–3,259` rows in Plant 2 (`IQ2d7wF4YD8zU1Q` has a `12,630`-minute gap).
3. **Many-to-one merge audit**: Joining on `["PLANT_ID", "DATE_TIME"]` yields `136,472` matched rows (`68,774` Plant 1 + `67,698` Plant 2), excludes `4` Plant 1 generation rows at `2020-06-03 14:00:00` lacking weather data, and identifies `25` weather-only timestamps in Plant 1.
4. **Empirical measurement-unit & scaling observations**: When `AC_POWER > 0`, empirical `DC_POWER / AC_POWER` median ratio is `10.2202` in Plant 1 vs. `1.0220` in Plant 2, and `TOTAL_YIELD` spans `6.18M–7.85M` (Plant 1) vs. `0–2.25B` (Plant 2, with `563` zero values). Original scales are preserved without rescaling; see [docs/DATA_DICTIONARY.md](DATA_DICTIONARY.md) and [docs/PREPROCESSING.md](PREPROCESSING.md).
5. **Chronological splitting**: Common midnight-aligned splits (`train`: `2020-05-15`–`2020-06-07`, `94,276` rows; `validation`: `2020-06-08`–`2020-06-12`, `21,120` rows; `test`: `2020-06-13`–`2020-06-17`, `21,076` rows) keep all inverters sharing a timestamp inside the same split with zero timestamp overlap.
