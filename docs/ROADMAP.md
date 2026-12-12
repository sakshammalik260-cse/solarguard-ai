# SolarGuard AI — Development Roadmap

## Phase Overview

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | Project foundation, monorepo setup, environment, minimal API & UI connectivity, docs | **Completed — `v0.1.0`** |
| **Phase 2** | Dataset validation, timestamp normalization, missing/duplicate audit, EDA, clean joins | **Completed — `v0.2.0`** |
| **Phase 3** | Linear Regression Model Development (simple & multiple LR, baselines, evaluation) | **Next — Linear Regression Model Development** |
| **Phase 4** | Residual-based potential underperformance detection, energy/financial loss estimation | Pending |
| **Phase 5** | Full FastAPI endpoints, Pydantic contracts, ML inference service integration | Pending |
| **Phase 6** | Solar Intelligence Command Center UI, charts, what-if simulator, math explainer | Pending |
| **Phase 7** | End-to-end frontend, backend, and ML integration | Pending |
| **Phase 8** | Comprehensive testing, edge-case hardening, scientific validation | Pending |
| **Phase 9** | Final documentation, deployment configuration (Vercel + Render), academic presentation prep | Pending |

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

## Phase 3 Prerequisites (Entry Criteria)

Before beginning Phase 3 (Linear Regression Model Development):

1. Phase 2 implementation reviewed, committed to `main`, tagged `v0.2.0`, and pushed to GitHub.
2. Explicit approval obtained to begin Phase 3 planning (`Plan → Review → Implement → Test → Review → Commit → Tag → Push → Next Phase`).
3. Models trained strictly on `data/processed/train.csv`, validated on `data/processed/validation.csv`, with `data/processed/test.csv` reserved strictly for final evaluation.
4. Primary algorithm remains Simple & Multiple Linear Regression using `IRRADIATION`, `AMBIENT_TEMPERATURE`, and `MODULE_TEMPERATURE` targeting `AC_POWER`.
