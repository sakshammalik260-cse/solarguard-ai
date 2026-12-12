# SolarGuard AI — Development Roadmap

## Phase Overview

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | Project foundation, monorepo setup, environment, minimal API & UI connectivity, docs | **Completed (`v0.1.0`)** |
| **Phase 2** | Dataset validation, timestamp normalization, missing/duplicate audit, EDA, clean joins | Next (Pending Approval) |
| **Phase 3** | Simple & Multiple Linear Regression training, chronological timestamp-grouped splits, baselines, metrics | Pending |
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

## Phase 2 Prerequisites (Entry Criteria)

Before beginning Phase 2 (Dataset Validation & EDA):

1. Phase 1 implementation verified, committed to `main`, tagged `v0.1.0`, and pushed to GitHub.
2. Explicit approval obtained to begin Phase 2 planning and execution (`Plan → Review → Implement → Test → Review → Commit → Tag → Push → Next Phase`).
3. Python `.venv/` verified with `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and `seaborn`.
4. All four CSV files in `data/raw/` verified against documented SHA-256 checksums.
5. No changes to raw files; processed outputs directed strictly to `data/processed/` and `reports/`.
