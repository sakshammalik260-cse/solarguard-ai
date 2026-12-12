# AGENTS.md — SolarGuard AI Engineering & ML Rules

These rules apply to all AI coding assistants and contributors working inside the `solar panel` repository.

## 1. Phase Discipline & Permanent Workflow

- Follow this permanent phase workflow for all development work:
  **Plan → Review → Implement → Test → Review → Commit → Tag → Push → Next Phase**
- Every subsequent phase must receive explicit user/maintainer review and approval before being committed, tagged, or pushed to GitHub.
- Respect the current development phase defined in `docs/ROADMAP.md`.
- Do not skip ahead to unapproved phases, fabricate metrics, or build placeholder mock dashboards with invented solar performance numbers.
- Never force push (`git push --force`) to any branch.

## 2. Dataset Integrity & Immutability

- **Never modify, overwrite, rename, or move** files in `data/raw/`.
- Do not download replacement datasets or generate synthetic datasets to replace the Kaggle Solar Power Generation data.
- Keep `data/raw/*.csv` untracked in Git (`.gitignore`); store derived intermediate datasets strictly in `data/processed/`.
- Account for timestamp format differences (`Plant_1_Generation_Data.csv` uses `DD-MM-YYYY HH:MM`; the other three CSVs use `YYYY-MM-DD HH:MM:SS`).

## 3. Machine Learning Integrity

- **Primary Algorithm**: Linear Regression (Simple and Multiple Linear Regression) must remain the primary model throughout the project.
- **No Data Leakage**:
  - Use chronological train / validation / test splits.
  - Keep all inverter observations sharing the same timestamp inside the same split.
  - Fit scalers/transformers strictly on training data.
- **Evaluation**:
  - Report daytime and overall metrics separately.
  - Compare Simple vs. Multiple Linear Regression against baseline predictors using MAE, MSE, RMSE, and R².
  - Never fabricate evaluation scores, residuals, or accuracy claims.
- **Domain Semantics**:
  - Residual alerts indicate **potential underperformance**, never confirmed equipment faults.
  - Financial loss calculations must convert power to energy using explicit measurement interval durations and explicitly stated tariffs.
  - Contemporaneous weather-based predictions must never be labeled as future forecasts without future weather inputs.

## 4. Architecture & Code Quality

- Keep all code modular inside the monorepo structure (`frontend/`, `backend/`, `ml/`, `tests/`, `scripts/`, `docs/`).
- Do not introduce unnecessary databases, authentication layers, or paid external APIs during initial phases.
- Backend: Python, FastAPI, Pydantic v2 typed schemas, UTC timestamps, restricted CORS origins, Ruff linting, Pytest tests.
- Frontend: React, strict TypeScript (`tsc -b`), Vite, Tailwind CSS, ESLint, typed API clients, and Vite proxy for local `/api` requests.
- Environment variables:
  - Backend loads settings from root `.env` (template: `.env.example`).
  - Frontend loads `VITE_*` variables from `frontend/.env` (template: `frontend/.env.example`).
  - Never commit `.env` files or secrets.

## 5. Windows & PowerShell Compatibility

- Write scripts, commands, and documentation compatible with **Windows PowerShell 5.1+**.
- Avoid assuming POSIX shell utilities (`grep`, `rm -rf`, `&&` chaining in older PowerShell); use PowerShell cmdlets or `;` with `$LASTEXITCODE` checks.
- Do not install Python or Node dependencies globally when `.venv` or `frontend/node_modules` suffices.
- Never claim tests, lint, or builds pass without running them after the final edit and observing the actual output.
