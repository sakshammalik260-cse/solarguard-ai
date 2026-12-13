# SolarGuard AI — Development Roadmap

## Phase Overview

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | Project foundation, monorepo setup, environment, minimal API & UI connectivity, docs | **Completed — `v0.1.0`** |
| **Phase 2** | Dataset validation, timestamp normalization, missing/duplicate audit, EDA, clean joins | **Completed — `v0.2.0`** |
| **Phase 3** | Linear Regression Model Development (simple & multiple LR, baselines, evaluation) | **Completed — `v0.3.0`** |
| **Phase 4** | Residual-based potential underperformance detection, energy/financial scenarios | **Completed — `v0.4.0`** |
| **Phase 5** | FastAPI Backend Development and Analytical Service Integration | **Completed — `v0.5.0`** |
| **Phase 6** | Solar Intelligence Command Center UI, charts, what-if simulator, math explainer | **Completed — `v0.6.0`** |
| **Phase 7** | End-to-end frontend, backend, and ML integration | **Completed — `v0.7.0`** |
| **Phase 8** | Comprehensive testing, edge-case hardening, scientific validation | **Protocol prepared; held-out evaluation awaits owner approval file** |
| **Phase 9** | Independent synthetic public demo and static deployment preparation | **Netlify static candidate implemented locally; owner publication and browser acceptance pending** |

---

## Phase 1 Deliverables (Verified & Complete — `v0.1.0`)

- Verified read-only integrity (SHA-256, schema, row counts) of the 4 raw CSV files.
- Local Git initialization with `.gitignore` excluding `.venv/`, `node_modules/`, `.env`, `data/raw/*.csv`, `data/processed/`, `models/`, and `reports/`.
- Modular monorepo layout (`frontend/`, `backend/`, `ml/`, `data/`, `models/`, `notebooks/`, `reports/`, `scripts/`, `tests/`, `docs/`).
- Python virtual environment (`.venv/`) with pinned backend and ML dependencies.
- Minimal FastAPI service with `GET /api/v1/health`, typed Pydantic response schema, local CORS, and Pytest smoke tests.
- Minimal React + TypeScript + Vite + Tailwind CSS foundation page verifying live `/api/v1/health` connectivity through the Vite proxy.
- Governance and architecture documentation (`README.md`, `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/DATASET.md`, `docs/ROADMAP.md`).

---

## Phase 2 Deliverables (Completed — `v0.2.0`)

- Modular preprocessing pipeline under `ml/preprocessing/` (`schemas.py`, `loader.py`, `audit.py`, `pipeline.py`, `eda.py`) and CLI runner `scripts/run_phase2_preprocessing.py`.
- Validated explicit timestamp normalization and outer-merge + inner-merge audit (`136,472` matched rows, `4` unmatched generation rows, `25` Plant 1 weather-only timestamps).
- Comprehensive 4-level missing observation audit, temporal interval continuity fields, empirical DC/AC scaling audit, and training-only irradiation threshold sensitivity analysis.
- Common midnight-aligned chronological splits (`94,276` train, `21,120` validation, `21,076` test) with zero timestamp overlap.
- Deterministic processed CSVs (`data/processed/*.csv`), machine-readable JSON manifests (`reports/*.json`), and 11 EDA figures (`reports/figures/*.png`).
- Fast fixture-based unit tests (`tests/test_preprocessing.py`) and real-dataset integration tests (`tests/test_preprocessing_integration.py`).
- Updated documentation: `docs/DATASET.md`, `docs/DATA_DICTIONARY.md`, `docs/PREPROCESSING.md`, `docs/ROADMAP.md`, and `README.md`.

---

## Phase 3 Deliverables (Completed — `v0.3.0`)

- Modular training (`ml/training/`), evaluation (`ml/evaluation/`), and inference (`ml/inference/`) packages with CLI runners (`scripts/train_models.py`, `scripts/evaluate_models.py`).
- Twelve serialized predictors (`B1–B2`, `Z1–Z2`, `M1–M4`, `R1–R4`) in `models/phase3/` with SHA-256 checksums in `models/phase3/model_registry.json`.
- Deterministic validation evaluation across four populations, `raw` vs. `clip_zero` comparison, multicollinearity diagnostics, supplementary per-inverter feasibility experiment, and 15 scientific figures in `reports/phase3/figures/`.
- Deterministic validation selection of `M1_plant_1_slr_observed` (Plant 1) and `M3_plant_2_slr_observed` (Plant 2), with `data/processed/test.csv` strictly reserved and unparsed.
- Unit and integration suites (`tests/test_model_training.py`, `tests/test_model_evaluation.py`, `tests/test_model_inference.py`) and updated docs (`docs/MODELING.md`, `docs/MODEL_EVALUATION.md`, `docs/ROADMAP.md`, `README.md`).

---

## Phase 4 Prerequisites (Entry Criteria)

Before beginning Phase 4 (Underperformance Detection & Loss Analytics):

1. Phase 3 implementation reviewed, committed to `main`, tagged `v0.3.0`, and pushed to GitHub.
2. Explicit approval obtained to begin Phase 4 planning (`Plan → Review → Implement → Test → Review → Commit → Tag → Push → Next Phase`).
3. Use selected models (`M1_plant_1_slr_observed`, `M3_plant_2_slr_observed`) under `clip_zero` policy and Phase 2 interval continuity fields (`INTERVAL_MINUTES`, `MISSING_INTERVAL_COUNT`) without extrapolating across missing gaps.

## Phase 4 Deliverables (Completed — `v0.4.0`)

The implementation adds training-only chronological residual calibration, separate reference-gap and zero-output signals, validation-only monitoring, exact 15-minute event continuity, expected-slot availability, trapezoidal native deficit integration, and explicit plant-specific financial scenarios. The provisional policy is irradiation `0.05`, residual quantile `0.05`, and three consecutive observations, using M1/R1 and M3/R3. Default financial results are native-only; no physical energy or money is enabled without explicit assumptions. Validation produced 2,143 unique affected observations, 776 with multiple signals, and 283 overlapping signal-specific persistent events. Trapezoidal integration covered 9,768 of 21,076 expected inverter intervals and associated 1,103 unique intervals with persistent events. Two complete runs had identical hashes for 14 structured reports and 15 figures. See [MONITORING.md](MONITORING.md), [ENERGY_ANALYTICS.md](ENERGY_ANALYTICS.md), and [FINANCIAL_ANALYTICS.md](FINANCIAL_ANALYTICS.md) for methods, limitations, and reproduction.

## Phase 5 Deliverables (Completed — `v0.5.0`)

The existing FastAPI application exposes 18 typed `/api/v1` endpoints for health/readiness, dashboard, plant/inverter roster, Phase 3 model explanation and inference, authorized history, Phase 4 monitoring and availability, interval-aware energy, explicit financial scenarios, simulator responses, and dataset context. A centralized read-only repository validates artifact fingerprints and versions at startup, maintains a snapshot identity, loads selected models, and bounds lazy caches. Missing artifacts degrade readiness without hiding liveness or docs. The reserved test partition remains inaccessible. Source fixes cover empty and absent-inverter interval grids, financial arithmetic overflow and two-plant combination rules, monitoring-policy validation, and Pytest temporary-directory reliability. Provenance distinguishes training history, validation history, interactive inputs, and model/dataset metadata; cross-partition history windows are rejected. See [API.md](API.md) and [API_CONTRACTS.md](API_CONTRACTS.md).

## Phase 6 deliverables (Completed — `v0.6.0`)

Nine React workspaces and a responsive industrial shell consume the Phase 5 analytical API. They cover historical overview, plants, inverters, monitoring, regression prediction, what-if comparison, explicit financial scenarios, interactive OLS education and dataset provenance. See [FRONTEND.md](FRONTEND.md), [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md), and [FRONTEND_API_INTEGRATION.md](FRONTEND_API_INTEGRATION.md).

## Phase 7 deliverables (Completed — `v0.7.0`)

Six bounded diagnostic contracts expose validated monitoring observations, comparable actual/observed-model/reference-model power, deterministic real-data regression and residual samples, training calibration summaries, and expected-grid availability. Existing pages render these with explicit provenance and scientific labels. Reserved test evaluation is deferred to a separate Phase 8 approval. See [INTEGRATION.md](INTEGRATION.md) and [SCIENTIFIC_VISUALIZATIONS.md](SCIENTIFIC_VISUALIZATIONS.md).

Implementation closure has automated frontend, backend and real-artifact verification. Full visual checks across all nine pages and the specified breakpoints, saved screenshots, browser end-to-end workflows and a formal accessibility audit remain pending owner review using the manual checklist in [INTEGRATION.md](INTEGRATION.md). These checks are not represented as passed by the automated suites.

## Phase 8 preparation (reviewed; reserved-test approval-file gate remains)

The pre-evaluation protocol freezes all twelve production models, the provisional monitoring policy, eight plant/bin thresholds, partition boundaries and evaluation/reporting decisions. A guarded runner checks the frozen fingerprints and reproduces authorized validation metrics. Synthetic fixtures cover partition rejection and interval/financial arithmetic. Nine final report contracts and three descriptive figures are prepared but remain unpopulated for the reserved test. Full browser acceptance remains open. See [SCIENTIFIC_PROTOCOL.md](SCIENTIFIC_PROTOCOL.md), [VALIDATION.md](VALIDATION.md) and [QUALITY_ASSURANCE.md](QUALITY_ASSURANCE.md). A pre-existing preprocessing integration test parsed raw reserved-calendar rows during Phase 8 preparation, contrary to the requested gate; no held-out model or monitoring evaluation was run. Owner review of this deviation is required before proceeding.

## Phase 9 public demo release candidate (`v1.0.0-rc.1`)

The separate public edition generates fictional Aster/Boreal weather and inverter readings with fixed seed `26013`, then fits and evaluates its own regression models and calibrates its own provisional monitoring reports. Its 37-file runtime bundle is isolated from the protected academic data and carries a synthetic provenance manifest. All nine pages and 24 API contracts remain available. The API uses `DEMO_` model identifiers, `demo-` versions and snapshot IDs, fictional plant labels, and `edition: synthetic_demo`. The frontend displays a persistent synthetic-data banner. Financial calculations remain native-only without explicit conversions and tariffs. Two local builds reproduced all 37 runtime file hashes. See [DEPLOYMENT.md](DEPLOYMENT.md).

The public candidate now exports an allowlisted, synthetic-only train/validation projection to eight compact JSON assets. A TypeScript adapter implements the 24 frontend API contracts in the browser, including fitted linear regression prediction, interval-aware monitoring and hypothetical financial scenarios. The static Netlify build needs no Python service or Docker and retains all nine pages. The academic FastAPI application and protected artifacts remain available locally. Browser visual acceptance and Netlify HTTPS deployment have not been observed; the owner will publish only after review. The Phase 8 academic held-out evaluation is still pending owner authorization and has not been run. See [DEPLOYMENT.md](DEPLOYMENT.md).
