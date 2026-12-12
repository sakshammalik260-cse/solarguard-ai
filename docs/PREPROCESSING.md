# SolarGuard AI — Phase 2 Preprocessing & EDA Documentation

## 1. Pipeline Architecture & Execution

Phase 2 is implemented as a deterministic, read-only-input pipeline under `ml/preprocessing/` with a Windows-compatible CLI runner:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2_preprocessing.py
```

- **Modules**:
  - `ml/preprocessing/schemas.py`: Raw file specs, expected SHA-256 hashes, explicit feature/diagnostic/forbidden column contracts, and split boundaries.
  - `ml/preprocessing/loader.py`: SHA-256 integrity checks, strict column/numeric/finite/timestamp validation, and duplicate-key enforcement.
  - `ml/preprocessing/audit.py`: Outer-merge anti-join auditing, 4-level missing observation analysis, empirical DC/AC ratio audit, training-only statistics & threshold sensitivity, and split overlap verification.
  - `ml/preprocessing/pipeline.py`: Validated many-to-one merges, interval continuity metadata, deterministic CSV export (`lineterminator="\n"`), and machine-readable JSON manifests.
  - `ml/preprocessing/eda.py`: Generates 11 high-contrast EDA figures in `reports/figures/` strictly separating full-calendar structural audits from training-only analytical visualizations.

---

## 2. Timestamp Parsing & Interval Continuity

- **Explicit Formats**:
  - `Plant_1_Generation_Data.csv`: `%d-%m-%Y %H:%M`
  - `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, `Plant_2_Weather_Sensor_Data.csv`: `%Y-%m-%d %H:%M:%S`
- **Timezone Semantics**: Timestamps are stored as naive local plant clock (`YYYY-MM-DD HH:MM:SS`) because source metadata does not specify an IANA timezone or UTC offset.
- **Interval Continuity Policy**:
  - Nominal sampling interval is `15` minutes across `3,264` expected calendar slots (`2020-05-15 00:00:00` to `2020-06-17 23:45:00`).
  - Missing observations are **never** interpolated or interpreted as zero generation.
  - Each row records `INTERVAL_MINUTES`, `MISSING_INTERVAL_COUNT`, and `CONTINUITY_STATUS` so downstream energy/financial calculations in Phase 4 do not blindly extrapolate across outages.

---

## 3. Merge Strategy & Anti-Join Audit

- **Keys & Cardinality**: Generation and weather tables are joined on `["PLANT_ID", "DATE_TIME"]` with `validate="many_to_one"` after confirming weather uniqueness and identical `PLANT_ID`s (never on `SOURCE_KEY`).
- **Outer Merge Audit (`reports/merge_audit.json`)**:
  - **Plant 1**: `68,774` matched rows (`99.9942%` of `68,778` generation rows), **`4` unmatched generation rows** at `2020-06-03 14:00:00` (excluded from inner-joined modeling table because weather data is absent), and **`25` weather-only timestamps** (`99.2143%` utilization of `3,182` weather rows).
  - **Plant 2**: `67,698` matched rows (`100.0%` of generation and weather rows), `0` unmatched generation rows, `0` weather-only timestamps.
  - **Combined Matched Modeling Rows**: **`136,472`**.

---

## 4. Missing Observations, Daytime Cutoff & Unit Uncertainties

1. **Missingness Breakdown (`reports/phase2_data_quality_audit.json`)**:
   - **Plant 1**: `106` missing plant generation slots (`96.7525%` of `3,264`), `82` missing weather slots (`97.4877%` of `3,264`), `698` missing inverter observations at available plant timestamps (`98.9953%` of `69,476`), and `3,030` missing on the full `71,808`-slot calendar grid (`95.7804%`).
   - **Plant 2**: `5` missing plant generation slots (`99.8468%` of `3,264`), `5` missing weather slots (`99.8468%` of `3,264`), `4,000` missing inverter observations at available plant timestamps (`94.4210%` of `71,698`), and `4,110` missing on the full `71,808`-slot calendar grid (`94.2764%`). Inverter `IQ2d7wF4YD8zU1Q` has `2,355` rows (`72.2614%` of available timestamps, max gap `12,630` min).
2. **Positive-Irradiation Zero-Power Limitation**:
   - `IS_DAYTIME` (`IRRADIATION > 0`) is only an initial positive-irradiation indicator; low twilight irradiation (`0 < IRRADIATION < 0.01`) accounts for `943` of `1,028` zero-AC training rows in Plant 1 (`3.8352%` at `> 0.0` vs `0.3373%` at `>= 0.01` and `0.1917%` at `>= 0.20`).
   - By contrast, Plant 2 retains `2,796` zero-AC training rows (`15.7397%`) even at `IRRADIATION >= 0.20` (`4,847` or `18.2671%` at `> 0.0`).
   - All zero-power observations are preserved and flagged via `IS_DAYTIME_ZERO_AC` without labeling them as confirmed equipment failures.
3. **Measurement Unit & Scaling Uncertainty**:
   - Empirical `DC_POWER / AC_POWER` median ratio (`AC_POWER > 0`): **`10.2202`** in Plant 1 vs **`1.0220`** in Plant 2.
   - Because source metadata does not confirm physical units (e.g., W vs kW or 10× scaling), original values are preserved unscaled, outputs are described in dataset-native power units, and `DC_POWER` / `DAILY_YIELD` / `TOTAL_YIELD` are excluded from regression features.

---

## 5. Chronological Splitting & Leakage Prevention

Common midnight-aligned chronological boundaries (`reports/split_manifest.json`) keep all inverters sharing a timestamp in the same split with **0 timestamp overlap**:

| Partition | Date Range | Total Rows (%) | Unique Timestamps | Plant 1 Rows | Plant 2 Rows |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Train** | `2020-05-15` to `2020-06-07` | `94,276` (`69.08%`) | `2,302` | `47,698` | `46,578` |
| **Validation** | `2020-06-08` to `2020-06-12` | `21,120` (`15.48%`) | `480` | `10,560` | `10,560` |
| **Test (Reserved)** | `2020-06-13` to `2020-06-17` | `21,076` (`15.44%`) | `480` | `10,516` | `10,560` |
| **Total** | `2020-05-15` to `2020-06-17` | `136,472` (`100.0%`) | `3,262` | `68,774` | `67,698` |

- **Weather Statistics Scope**: Training-only weather summaries (`weather_stats_unique_plant_timestamps` in `reports/phase2_data_quality_audit.json`) and hourly/daily weather plots are computed from unique `(PLANT_ID, DATE_TIME)` weather observations **associated with matched generation records** (`2,199` timestamps for Plant 1 train; `2,299` for Plant 2 train), rather than all raw weather sensor timestamps (since `23` of Plant 1's `25` weather-only timestamps fall in the training date range and have no generation records).
- **Concurrent Pytest Limitation**: `pyproject.toml` sets `--basetemp=.pytest_cache/basetemp` so `tmp_path` fixtures stay writable inside the workspace on Windows. Because this temporary directory path is fixed, running multiple `pytest` sessions concurrently in the same working tree can cause cleanup collisions; pass `--basetemp=<unique_dir>` when running concurrent sessions.

---

## 6. Generated Local Artifacts (Git-Ignored)

- **Processed CSVs (`data/processed/`)**: `plant_1_merged.csv`, `plant_2_merged.csv`, `solar_merged_all.csv`, `train.csv`, `validation.csv`, `test.csv`.
- **Machine-Readable Reports (`reports/`)**: `phase2_data_quality_audit.json`, `merge_audit.json`, `split_manifest.json`, `preprocessing_manifest.json`.
- **EDA Figures (`reports/figures/`)**: 11 PNG figures (`01_missing_data_and_temporal_coverage.png` through `11_chronological_split_boundaries.png`).
